"""Build the per-case feature rows that scripts/reliability.py fits on. DEV split only.

For every judged dev case (a verdict row with both winners known) it computes
  correct              the pipeline's winner call equals the real winner
  confidence           the existing composite confidence (the baseline to beat)
  precedent_similarity mean relevance of the top-3 retrieved precedents
  self_consistency     share of k repeated runs that give the same winner as the first run. With the scripted engine every run is identical, so this is
                       1.0 by construction and the feature carries no information; the output says so. Use --live-llm --runs 3 for a real value (costs
                       3 pipeline runs per case).
  clf_agrees           1 if an independent description-only text classifier (TF-IDF + logistic regression) predicts the same winner as the pipeline.
                       The classifier's prediction for each case comes from a model that never saw that case (5-fold out-of-fold, dev cases only).
Test-split cases are never read: the script takes the dev ids from the frozen manifest and drops everything else before computing anything.

Run (from backend/):
  python -m scripts.build_reliability_features --verdicts data_cache/real_judgment_verdict_comparison.json --out data_cache/reliability_features.json
  python -m scripts.reliability --features data_cache/reliability_features.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

DATA = Path(__file__).resolve().parent.parent / "data_cache"
GOOD = ("match", "partial", "mismatch")


def oof_classifier_predictions(texts: list[str], labels: list[bool], folds: int = 5, seed: int = 11) -> list[bool]:
    """Out-of-fold winner predictions from a description-only TF-IDF + logistic regression. Each case is predicted by a model fitted without it."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline

    y = [bool(v) for v in labels]
    if all(y) or not any(y):
        raise ValueError("the real winner is the same for every dev case: no classifier can be fitted")
    out = [False] * len(texts)
    for tr, te in StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(texts, y):
        clf = make_pipeline(TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, min_df=2),
                            LogisticRegression(max_iter=1000))
        clf.fit([texts[i] for i in tr], [y[i] for i in tr])
        for i, p in zip(te, clf.predict([texts[i] for i in te])):
            out[i] = bool(p)
    return out


def build_rows(cases: dict[str, dict], verdicts: list[dict], dev_ids: set[str], runner, runs: int = 1) -> tuple[list[dict], dict]:
    """runner(case) -> the dict run_and_capture returns (or None if the pipeline escalated). Injectable so the logic is testable without a pipeline."""
    chosen = [v for v in verdicts if v.get("verdict") in GOOD and v["case_id"] in dev_ids and v["case_id"] in cases
              and v.get("claimant_prevailed_ai") is not None and v.get("claimant_prevailed_real") is not None]
    texts = [cases[v["case_id"]]["case_description"] for v in chosen]
    clf = oof_classifier_predictions(texts, [v["claimant_prevailed_real"] for v in chosen])
    rows, skipped = [], 0
    for v, clf_pred in zip(chosen, clf):
        first = runner(cases[v["case_id"]])
        if first is None or first.get("claimant_prevailed_ai") is None:
            skipped += 1
            continue
        winners = [first["claimant_prevailed_ai"]]
        for _ in range(runs - 1):
            again = runner(cases[v["case_id"]])
            winners.append(again["claimant_prevailed_ai"] if again else None)
        rows.append({
            "case_id": v["case_id"],
            "correct": bool(first["claimant_prevailed_ai"]) == bool(v["claimant_prevailed_real"]),
            "confidence": first.get("confidence"),
            "precedent_similarity": first.get("precedent_similarity"),
            "self_consistency": sum(w == winners[0] for w in winners) / len(winners),
            "clf_agrees": int(bool(first["claimant_prevailed_ai"]) == clf_pred),
        })
    meta = {"dev_cases_in_verdicts": len(chosen), "rows": len(rows), "skipped_escalated": skipped, "runs": runs,
            "self_consistency_informative": any(r["self_consistency"] < 1.0 for r in rows)}
    return rows, meta


def main() -> int:
    from scripts import judge_real_outcomes as j

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verdicts", default=str(j.OUT_PATH))
    ap.add_argument("--manifest", default=str(DATA / "heldout_manifest.json"))
    ap.add_argument("--out", default=str(DATA / "reliability_features.json"))
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--live-llm", action="store_true")
    args = ap.parse_args()
    if args.runs > 1 and not args.live_llm:
        print("note: --runs > 1 without --live-llm repeats a deterministic engine; self_consistency will be 1.0 for every case")
    dev_ids = set(json.loads(Path(args.manifest).read_text(encoding="utf-8")).get("dev_ids") or [])
    if not dev_ids:
        print("ERROR: no dev ids in the manifest (python -m scripts.freeze_heldout first)")
        return 1
    cases = {c["case_id"]: c for c in json.loads(j.DATASET_PATH.read_text(encoding="utf-8"))}
    verdicts = json.loads(Path(args.verdicts).read_text(encoding="utf-8"))
    rows, meta = build_rows(cases, verdicts, dev_ids, lambda c: j.run_and_capture(c, live_llm=args.live_llm), args.runs)
    Path(args.out).write_text(json.dumps(rows), encoding="utf-8")
    print(json.dumps(meta))
    if not meta["self_consistency_informative"]:
        print("WARNING: self_consistency is constant, so scripts.reliability will leave it out of the fit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
