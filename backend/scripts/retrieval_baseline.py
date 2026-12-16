"""Retrieval-only baseline (Paper 1): predict the claimant-win label of the TOP-1 retrieved precedent, with no model call at all.

Why: the LLM systems with retrieval see the retrieved precedents' outcomes. If "copy the nearest precedent's label" scores as well as them, the retrieval pool (derived from dev
cases, 82.5% claimant wins) is carrying the result, not the model. Same retrieval as the zero-shot-with-retrieval system: `paper1_hc_dev.retrieve_for` (keyword scoring, forced by the run, the
case's own dev precedent and its registered siblings never retrieved for it). No LLM, no API, no cost.

Label of a precedent = `app.core.outcome.claimant_prevailed(outcome, relief_amount_ratio)`: "dismissed" -> respondent; money or non-monetary relief -> claimant; a type that decides no winner
(arbitration referral) -> no label. A case with no retrieved precedent, or a top-1 with no label, is an ABSTENTION (counted wrong by the analysis, as everywhere in Paper 1).

Commands (from backend/):
  python -m scripts.retrieval_baseline hc --n 200                         # High Court dev pilot, 217 bundled precedents, as the pilot's retrieval
  python -m scripts.retrieval_baseline district                           # district dev (laptop): needs the frozen manifest, dev precedents, sibling exclusions, like the run
  python -m scripts.retrieval_baseline merge --predictions <predictions.json> --baseline <retrieval_baseline.json> --out <new predictions.json>   # adds system `retrieval_top1`; never overwrites
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, ".")

SYSTEM = "retrieval_top1"
DATA = Path(__file__).resolve().parent.parent / "data_cache"


def precedent_label(p: dict) -> bool | None:
    from app.core import outcome

    ratio = p.get("relief_amount_ratio")
    return outcome.claimant_prevailed(p.get("outcome"), 1.0 if ratio is None else ratio)


def predict_one(case: dict, retrieve=None) -> dict:
    """{'claimant_prevailed_ai': bool|None, 'precedent_id', 'precedent_outcome', 'abstained': bool}. `retrieve(case)` -> ranked precedents (default: the run's retrieval)."""
    if retrieve is None:
        from scripts.paper1_hc_dev import retrieve_for as retrieve
    precs = retrieve(case) or []
    if not precs:
        return {"claimant_prevailed_ai": None, "abstained": True, "reason": "no precedent retrieved"}
    top = precs[0]
    lab = precedent_label(top)
    if lab is None:
        return {"claimant_prevailed_ai": None, "abstained": True, "reason": "top-1 precedent decides no winner", "precedent_id": top.get("id"), "precedent_outcome": top.get("outcome")}
    return {"claimant_prevailed_ai": lab, "abstained": False, "precedent_id": top.get("id"), "precedent_outcome": top.get("outcome")}


def predict(cases: list[dict], retrieve=None) -> list[dict]:
    return [predict_one(c, retrieve) for c in cases]


def summary(cases: list[dict], preds: list[dict]) -> dict:
    ans = [(c["y"] if "y" in c else c.get("claimant_prevailed_real_label"), p["claimant_prevailed_ai"]) for c, p in zip(cases, preds)]
    n = len(ans)
    answered = [(y, a) for y, a in ans if isinstance(a, bool)]
    correct = sum(1 for y, a in answered if y == a)
    return {"n": n, "coverage": len(answered) / n if n else None, "accuracy_all_abstain_wrong": correct / n if n else None,
            "accuracy_answered": correct / len(answered) if answered else None,
            "share_predicted_claimant": (sum(1 for _, a in answered if a) / len(answered)) if answered else None,
            "top1_outcome_counts": dict(collections.Counter(p.get("precedent_outcome") for p in preds))}


def merge(pred_doc: dict, base: dict) -> dict:
    by_id = {cid: p for cid, p in zip(base["case_ids"], base["predictions"][SYSTEM])}
    missing = [c["case_id"] for c in pred_doc["cases"] if c["case_id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} cases of the predictions file are not in the baseline file (e.g. {missing[:3]})")
    out = json.loads(json.dumps(pred_doc))
    out["predictions"][SYSTEM] = [by_id[c["case_id"]] for c in pred_doc["cases"]]
    return out


def _write(path: Path, cases: list[dict], preds: list[dict], extra: dict) -> None:
    from app import rag

    doc = {"system": SYSTEM, "n": len(cases), "case_ids": [c["case_id"] for c in cases], "predictions": {SYSTEM: preds}, "summary": summary(cases, preds),
           "retrieval": {"method": "keyword (forced)", "method_counts": rag.method_counts(), **extra}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(doc["summary"], indent=1))
    print(f"saved -> {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hc")
    h.add_argument("--n", type=int, default=200)
    h.add_argument("--out", default=str(DATA / "paper1" / "hc_dev_pilot" / "retrieval_baseline.json"))
    d = sub.add_parser("district")
    d.add_argument("--manifest", default=str(DATA / "heldout_manifest_all.json"))
    d.add_argument("--cases", default=str(DATA / "eval_judgments_with_signals.json"))
    d.add_argument("--cache-dir", default=str(DATA / "indiankanoon"))
    d.add_argument("--dev-precedents", default=str(DATA / "dev_precedents.json"))
    d.add_argument("--sibling-exclusions", default=str(DATA / "sibling_exclusions.json"))
    d.add_argument("--limit", type=int, default=None)
    d.add_argument("--out", default="data_cache/paper1/district_dev/retrieval_baseline.json")
    m = sub.add_parser("merge")
    m.add_argument("--predictions", required=True)
    m.add_argument("--baseline", required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "merge":
        if Path(a.out).resolve() == Path(a.predictions).resolve():
            print("refusing to overwrite the predictions file; give a new --out")
            return 2
        out = merge(json.loads(Path(a.predictions).read_text(encoding="utf-8")), json.loads(Path(a.baseline).read_text(encoding="utf-8")))
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {a.out} with system {SYSTEM}")
        return 0

    os.environ["DIGINYAYA_RETRIEVAL"] = "keyword"
    from app import rag
    if a.cmd == "hc":
        from scripts.paper1_hc_dev import load_dev
        cases = load_dev(a.n)
        for c in cases:                                    # the pilot's label field, as paper1_hc_dev sets it
            c.setdefault("y", c.get("claimant_prevailed_real_label"))
        rag.set_sibling_exclusions({})
        _write(Path(a.out), cases, predict(cases), {"precedent_pool": "217 bundled precedents", "sibling_exclusions": 0})
        return 0
    # district: identical wiring to scripts/paper1_district_dev.py
    from scripts import judge_real_outcomes as j
    from scripts.paper1_district_dev import dev_precedents_outside_dev, load_dev_district, load_sibling_exclusions
    for p in (a.manifest, a.cases, a.dev_precedents, a.sibling_exclusions):
        if not Path(p).exists():
            print(f"Not found: {p}. This needs the district corpus and the run's dev precedents on this machine.")
            return 2
    bad = dev_precedents_outside_dev(Path(a.dev_precedents), Path(a.manifest))
    if bad:
        print(f"Refusing: {len(bad)} dev precedents are not from the frozen dev split")
        return 2
    sib, err = load_sibling_exclusions(Path(a.sibling_exclusions), Path(a.dev_precedents), Path(a.manifest))
    if err:
        print(f"Refusing: {err}")
        return 2
    os.environ["DIGINYAYA_EXTRA_PRECEDENTS"] = str(Path(a.dev_precedents).resolve())
    rag.set_sibling_exclusions(sib)
    cases = load_dev_district(Path(a.manifest), Path(a.cases), Path(a.cache_dir))
    kept = []
    for c in cases[: a.limit] if a.limit else cases:
        rw = j.real_winner(c)                                # cached reading only unless a case was never read; this is the run's own scorer and may call the LLM for uncached cases
        if isinstance(rw["value"], bool):
            c["y"] = rw["value"]
            kept.append(c)
    _write(Path(a.out), kept, predict(kept), {"precedent_pool": "217 bundled + dev-derived", "dev_precedents": a.dev_precedents, "sibling_exclusion_pairs": sum(len(v) for v in sib.values())})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
