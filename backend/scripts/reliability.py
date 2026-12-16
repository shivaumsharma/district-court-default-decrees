"""Does a confidence score actually predict mistakes? Measure it (AUROC, selective accuracy), and fit a better one on the DEV split only.

Background: the pipeline's composite confidence (app/core/confidence.py) is built from input completeness, retrieval coverage, validator
corrections and citation survival. None of those says whether the winner call is right, and its correlation with full match is 0.19 (point-biserial; not winner correctness). A
correlation is not an AUROC, so this module reports AUROC properly (probability that a randomly chosen correct call scores higher than a
randomly chosen wrong one; 0.5 = useless, 1.0 = perfect), with a bootstrap interval, plus accuracy among the most-confident calls.

Candidate signals that can predict a mistake (computed per case elsewhere, supplied here as a JSON list of rows):
  clf_agrees          1 if the pipeline's winner equals an independent description-only text classifier's call (out-of-fold on dev), else 0
  self_consistency    share of k repeated runs (live LLM) that give the pipeline's winner; constant 1.0 for the scripted engine, so only informative live
  precedent_similarity  mean similarity of the retrieved precedents to the case
  confidence          the existing composite score (the baseline to beat)
Row: {"case_id", "correct": bool, "clf_agrees"?, "self_consistency"?, "precedent_similarity"?, "confidence"?}

Discipline (this is what keeps the later test result honest):
  * fit() refuses any row whose case id is not in the dev ids it is given; the CLI takes the dev ids from the frozen manifest and aborts if a
    test id is present. The test split is never used to choose features, weights or thresholds.
  * The fitted model is written to a JSON file whose content hash goes in the pre-registration; after that it is not changed.
  * Reported AUROC is out-of-fold on dev (each case scored by a model that never saw it), not training fit.

Run (from backend/):  python -m scripts.reliability --features data_cache/reliability_features.json --out data_cache/reliability_model.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

DATA = Path(__file__).resolve().parent.parent / "data_cache"
CANDIDATES = ("clf_agrees", "self_consistency", "precedent_similarity")


def auroc(scores, labels) -> float | None:
    """Mann-Whitney AUROC with average ranks for ties. None when only one class is present."""
    pairs = [(float(s), bool(y)) for s, y in zip(scores, labels) if s is not None]
    pos = sum(1 for _, y in pairs if y)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(len(pairs)), key=lambda i: pairs[i][0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and pairs[order[j + 1]][0] == pairs[order[i]][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum_pos = sum(r for r, (_, y) in zip(ranks, pairs) if y)
    return (rank_sum_pos - pos * (pos + 1) / 2) / (pos * neg)


def auroc_ci(scores, labels, reps: int = 2000, seed: int = 11) -> tuple[float, float] | None:
    import numpy as np

    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if y.all() or (~y).all():
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, len(y), len(y))
        a = auroc(s[idx], y[idx])
        if a is not None:
            vals.append(a)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def selective_accuracy(scores, correct, coverages=(1.0, 0.8, 0.6, 0.4)) -> dict:
    """Accuracy among the `coverage` fraction of cases the score is most confident about (ties broken by input order)."""
    order = sorted(range(len(scores)), key=lambda i: -float(scores[i]))
    out = {}
    for c in coverages:
        k = max(1, round(c * len(order)))
        kept = [bool(correct[i]) for i in order[:k]]
        out[str(c)] = {"n": k, "accuracy": sum(kept) / k}
    return out


def fit(rows: list[dict], dev_ids: set[str], folds: int = 5, seed: int = 11) -> dict:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    outside = [r["case_id"] for r in rows if r["case_id"] not in dev_ids]
    if outside:
        raise ValueError(f"{len(outside)} row(s) are not in the dev split (first: {outside[0]}). The reliability model is fitted on dev only.")
    feats = [f for f in CANDIDATES if all(f in r and r[f] is not None for r in rows)]
    dropped_constant = [f for f in feats if len({float(r[f]) for r in rows}) == 1]  # carries no information (e.g. self-consistency of a deterministic engine)
    feats = [f for f in feats if f not in dropped_constant]
    if not feats:
        raise ValueError("none of the candidate features is present on every row")
    X = np.array([[float(r[f]) for f in feats] for r in rows])
    y = np.array([bool(r["correct"]) for r in rows])
    if y.all() or (~y).all():
        raise ValueError("every call is correct (or every call is wrong): nothing to learn")
    oof = np.zeros(len(rows))
    for tr, te in StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y):
        m = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    final = LogisticRegression(max_iter=1000).fit(X, y)
    base = [r.get("confidence") for r in rows]
    have_base = all(b is not None for b in base)
    res = {
        "fit_on": "dev_only", "n": len(rows), "features": feats, "dropped_constant_features": dropped_constant,
        "coef": [float(c) for c in final.coef_[0]], "intercept": float(final.intercept_[0]),
        "base_rate_correct": float(y.mean()),
        "oof_auroc": auroc(oof, y), "oof_auroc_ci": auroc_ci(oof, y),
        "baseline_confidence_auroc": auroc(base, y) if have_base else None,
        "baseline_confidence_auroc_ci": auroc_ci(base, y) if have_base else None,
        "selective_accuracy_oof": selective_accuracy(list(oof), list(y)),
    }
    if "clf_agrees" in feats:
        ag = [bool(r["correct"]) for r in rows if r["clf_agrees"]]
        dis = [bool(r["correct"]) for r in rows if not r["clf_agrees"]]
        res["disagreement_rule"] = {"n_agree": len(ag), "accuracy_when_agree": (sum(ag) / len(ag)) if ag else None,
                                    "n_disagree": len(dis), "accuracy_when_disagree": (sum(dis) / len(dis)) if dis else None}
    res["model_hash"] = hashlib.sha256(json.dumps({k: res[k] for k in ("features", "coef", "intercept")}, sort_keys=True).encode()).hexdigest()[:16]
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", default=str(DATA / "heldout_manifest.json"))
    ap.add_argument("--out", default=str(DATA / "reliability_model.json"))
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    dev_ids = set(manifest.get("dev") or manifest.get("dev_ids") or [])
    if not dev_ids:
        print("ERROR: no dev ids found in the manifest (python -m scripts.freeze_heldout first)")
        return 1
    rows = json.loads(Path(args.features).read_text(encoding="utf-8"))
    res = fit(rows, dev_ids)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    ci = res["oof_auroc_ci"]
    print(f"n={res['n']} features={res['features']}  out-of-fold AUROC {res['oof_auroc']:.3f} (95% CI {ci[0]:.3f} to {ci[1]:.3f})")
    if res["baseline_confidence_auroc"] is not None:
        print(f"existing composite confidence AUROC {res['baseline_confidence_auroc']:.3f}")
    print("selective accuracy (out-of-fold):", {k: round(v["accuracy"], 3) for k, v in res["selective_accuracy_oof"].items()})
    print(f"model hash {res['model_hash']} -> {args.out}  (put this hash in the pre-registration, then do not change it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
