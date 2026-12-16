"""Paper-1 dev-set evaluation on the High Court second source (DEV IDS ONLY).

The district corpus, its verdict files and its held-out manifest are not available where this runs, so the dev corpus here is the High Court set's frozen DEV split
(`heldout_manifest_hc.json`). The test ids are never loaded: `load_dev` raises if a test id would enter, and tests/test_paper1_hc_dev.py checks it.

Systems, all given the SAME inputs (description, claim amount, case signals, and the pre-decision "respondent did not appear" fact):
  always_claimant · stratified_random (class proportions of the dev pool; mean over 1,000 draws) · ending_aware_rule (claimant if the respondent did not appear, else the dev
  majority class of the other cases) · tfidf_lr (TF-IDF 1-2-gram, min_df 2, sublinear + LogisticRegression C=1, 5-fold out-of-fold) · rule_engine (the scripted rule-based
  pipeline, the system evaluated in v1) · llm_pipeline (the multi-agent pipeline with the LLM engine, pinned model) · llm_zero_shot (one LLM call, no retrieval) ·
  llm_zero_shot_retrieval (one LLM call + the top-5 retrieved precedents).
The winner is the structured `claimant_prevailed` field (pipeline) or the JSON field `claimant_prevails` (single-call systems); nothing is decided by reading prose.
Real winner: the court's own disposal field (confirmed records only: field and an LLM reading agree). Label: "disposal-field label, pending validation".

Run (from backend/):  python -m scripts.paper1_hc_dev --n 200 --out data_cache/paper1/hc_dev_pilot
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, ".")
from scripts import eval_models  # noqa: E402

HC_DIR = Path(__file__).resolve().parent.parent / "data_cache" / "hc_scale"
SALT = os.environ.get("PROJ_SPLIT_SALT", "WITHHELD-set-PROJ_SPLIT_SALT")  # real value withheld
SYSTEMS = ["always_claimant", "stratified_random", "ending_aware_rule", "tfidf_lr", "rule_engine", "rule_engine_outcome_first", "llm_zero_shot", "llm_zero_shot_retrieval",
           "llm_pipeline", "llm_pipeline_outcome_first"]


def load_dev(n: int | None = None, hc_dir: Path = HC_DIR, infile: str = "eval_hc_set_clean.json") -> list[dict]:
    """Confirmed-label DEV records only, in a fixed order (hash of id + salt); the first `n` form the pilot. Raises if any test id is present."""
    man = json.loads((hc_dir / "heldout_manifest_hc.json").read_text(encoding="utf-8"))
    dev, test = set(man["dev_ids"]), set(man["test_ids"])
    recs = [c for c in json.loads((hc_dir / infile).read_text(encoding="utf-8")) if c["case_id"] in dev]
    if any(c["case_id"] in test for c in recs):
        raise RuntimeError("a test-split case entered the dev set")
    recs.sort(key=lambda c: hashlib.sha256(f"{SALT}|{c['case_id']}".encode()).hexdigest())
    return recs[:n] if n else recs


# ---------------- prompts for the single-call systems ----------------
def _inputs(case: dict) -> dict:
    from scripts.run_real_judgment_eval import _infer_claim_amount, _infer_party_labels

    cl, rs = _infer_party_labels(case["case_description"])
    sig = case.get("signals") or {}
    if case.get("respondent_appeared") is False:
        defence = "The respondent did not appear and filed no defence."
    else:
        defence = sig.get("respondent_defense_summary") or "The respondent disputes the claim."
    return {"claimant": cl, "respondent": rs, "amount": _infer_claim_amount(case), "defence": defence, "evidence": sig.get("claimant_evidence_count")}


def decision_prompt(case: dict, precedents: list[dict] | None) -> str:
    i = _inputs(case)
    prec = ""
    if precedents:
        lines = [f"- {p['title']} ({p['year']}): {p['summary']} Outcome: {p['outcome']}; relief ratio {p['relief_amount_ratio']}." for p in precedents]
        prec = "\n\nSIMILAR DECIDED CASES (retrieved):\n" + "\n".join(lines)
    return (
        "You are deciding an Indian civil dispute from the facts below. Decide who prevails and the relief. "
        'Return JSON only: {"claimant_prevails": <true|false>, "relief_amount": <number in rupees or null>, "reason": "<=25 words"}. '
        '"claimant_prevails" is true if the claimant (whoever brought the claim) should get real relief, false if the respondent prevails or the claim fails.\n\n'
        f"FACTS:\n{case['case_description']}\n\nCLAIM AMOUNT: Rs. {i['amount']:,.0f}\nRESPONDENT'S POSITION: {i['defence']}"
        + (f"\nCLAIMANT EVIDENCE ITEMS: {i['evidence']}" if i["evidence"] is not None else "") + prec
    )


def retrieve_for(case: dict, k: int = 5) -> list[dict]:
    from app import rag
    from app.agents import nlp
    from app.data.loader import precedent_category
    from scripts.run_real_judgment_eval import CATEGORY_TO_DISPUTE_TYPE

    dt = CATEGORY_TO_DISPUTE_TYPE.get(case["category"], "consumer_dispute")
    # A dev precedent built FROM this case (DIGINYAYA_EXTRA_PRECEDENTS, scripts/build_dev_precedents.py) must never be retrieved for it, or the result is inflated.
    # The staged pipeline already blocks this in agents/research.py; this is the same block for the one-call zero-shot path.
    res = rag.retrieve(case["case_description"], nlp.extract_signals(case["case_description"]), category=precedent_category(dt), k=k,
                       exclude_source_case_id=case.get("case_id"))
    return res["precedents"]


def llm_decide(case: dict, with_retrieval: bool, attempts: int = 3) -> dict | None:
    from app import llm

    prompt = decision_prompt(case, retrieve_for(case) if with_retrieval else None)
    for a in range(attempts):
        got = llm.generate_json(prompt, system=llm.SYSTEM_PROMPT, max_tokens=2000, temperature=0.0, model=eval_models.pipeline_model())
        if isinstance(got, dict) and isinstance(got.get("claimant_prevails"), bool):
            return {"claimant_prevailed_ai": got["claimant_prevails"], "relief_amount": got.get("relief_amount"), "reason": got.get("reason")}
        if a < attempts - 1:
            time.sleep(35)
    return None


# ---------------- systems ----------------
def pipeline_decide(case: dict, live: bool, outcome_first: bool, attempts: int = 3) -> dict | None:
    from scripts import judge_real_outcomes as j

    cc = dict(case)
    if not outcome_first:
        cc.pop("respondent_appeared", None)
    for a in range(attempts):
        ai = j.run_and_capture(cc, live_llm=live)
        if ai is None:
            return {"escalated": True}
        if not (live and ai.get("llm_fallback")):
            return {"claimant_prevailed_ai": ai["claimant_prevailed_ai"], "confidence": ai.get("confidence"), "relief_type": ai["relief_type"],
                    "relief_amount": ai["relief_amount"], "engines": ai["engines"], "precedent_similarity": ai.get("precedent_similarity")}
        time.sleep(35)
    return {"llm_fallback_unresolved": True}


def run_parallel(cases: list[dict], fn, workers: int) -> list:
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, cases))


def tfidf_oof(cases: list[dict], folds: int = 5, seed: int = 11) -> list[bool]:
    from scripts.build_reliability_features import oof_classifier_predictions

    y = [bool(c["claimant_prevailed_real_label"]) for c in cases]
    folds = max(2, min(folds, sum(y), len(y) - sum(y)))        # a fold needs at least one case of each class
    return oof_classifier_predictions([c["case_description"] for c in cases], y, folds, seed)


def baseline_predictions(cases: list[dict]) -> dict[str, list[bool]]:
    y = [c["claimant_prevailed_real_label"] for c in cases]
    p = sum(y) / len(y)
    ex = [c.get("respondent_appeared") is False for c in cases]
    rest = [yy for yy, e in zip(y, ex) if not e]
    majority_rest = (sum(rest) / len(rest) >= 0.5) if rest else True
    rng = random.Random(11)
    return {"always_claimant": [True] * len(cases), "stratified_random": [rng.random() < p for _ in cases],
            "ending_aware_rule": [True if e else majority_rest for e in ex], "tfidf_lr": tfidf_oof(cases)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="data_cache/paper1/hc_dev_pilot")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--systems", nargs="+", default=SYSTEMS)
    a = ap.parse_args()
    stamp = eval_models.pin(use_llm=True)
    os.environ.setdefault("SARVAM_API_KEY", "proxy-injected")
    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_paper1.db")
    Path(os.environ["DIGINYAYA_DB"]).unlink(missing_ok=True)
    from app import db, llm
    db.init_db()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = load_dev(a.n)
    print(f"{len(cases)} dev cases; models: pipeline={stamp['pipeline_model']} judge={stamp['judge_model']}")
    preds: dict[str, list] = {}
    cost: dict[str, dict] = {}
    base = baseline_predictions(cases)
    preds.update({k: [{"claimant_prevailed_ai": v} for v in vs] for k, vs in base.items()})

    def phase(name: str, fn, live: bool):
        if name not in a.systems:
            return
        llm.reset_usage_totals()
        t = time.time()
        res = run_parallel(cases, fn, a.workers)
        cost[name] = {**llm.get_usage_totals(), "seconds": round(time.time() - t, 1), "cases": len(cases), "live_llm": live}
        preds[name] = res
        print(f"  {name}: {cost[name]}", flush=True)

    os.environ["DIGINYAYA_USE_LLM"] = "0"
    phase("rule_engine", lambda c: pipeline_decide(c, False, False), False)
    phase("rule_engine_outcome_first", lambda c: pipeline_decide(c, False, True), False)
    os.environ["DIGINYAYA_USE_LLM"] = "1"
    phase("llm_zero_shot", lambda c: llm_decide(c, False) or {"failed": True}, True)
    phase("llm_zero_shot_retrieval", lambda c: llm_decide(c, True) or {"failed": True}, True)
    phase("llm_pipeline", lambda c: pipeline_decide(c, True, False), True)
    phase("llm_pipeline_outcome_first", lambda c: pipeline_decide(c, True, True), True)

    (out / "predictions.json").write_text(json.dumps({
        "stamp": stamp, "split": "hc_dev", "n": len(cases), "label": "court disposal-field label, pending validation",
        "cases": [{"case_id": c["case_id"], "y": c["claimant_prevailed_real_label"], "category": c["category"], "year": (c.get("source") or {}).get("year"),
                   "respondent_appeared": c.get("respondent_appeared")} for c in cases],
        "predictions": preds, "usage": cost}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved -> {out / 'predictions.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
