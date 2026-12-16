"""Step 5 on the High Court DEV split: does the way inputs were built inflate accuracy? Dev ids only (paper1_hc_dev.load_dev refuses a test id).

Decider for every condition: the zero-shot LLM (the pilot's best system), pinned model, temperature 0. Four conditions on the same cases:
  original    : the pilot's llm_zero_shot predictions (inputs built from the full judgment by the extractor)
  rebuilt     : inputs rebuilt from the text BEFORE the decision (build_leakage_free_control.build_one: description and signals regenerated, outcome-language and judge-name rejected)
  positive    : the original input plus the court's recorded outcome appended. A harness that can detect leakage must score near the label ceiling here. If it does not, the control is meaningless.
  amount_mask : the original input with every rupee amount removed from the description and the claim-amount line withheld; tests the "amount echo" hypothesis on relief amounts.
The equivalence margin is FIXED IN ADVANCE at +/-5 accuracy points (constant MARGIN below, committed before the run). With n near 200 the paired interval is about +/-7 points wide, so
failing to establish equivalence is the expected, honest outcome; it is reported either way.
Labels: court disposal field ("pending validation"). Output: data_cache/paper1/hc_dev_leakage/predictions.json.

Run (from backend/):  SARVAM_API_KEY=proxy-injected python -m scripts.paper1_leakage_hc --n 200
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
from scripts import eval_models  # noqa: E402

MARGIN = 0.05                      # equivalence margin, fixed before any run
HC_DIR = Path(__file__).resolve().parent.parent / "data_cache"
TEXT_DIRS = [HC_DIR / "hc_scale" / "texts", HC_DIR / "hc_pilot" / "texts"]
_CURRENCY = re.compile(r"(?:Rs\.?|INR|₹|Rupees)\s*[\d,]+(?:\.\d+)?(?:\s*/-)?(?:\s*(?:lakhs?|crores?|thousand))?|\b\d+(?:\.\d+)?\s*(?:lakhs?|crores?)\b", re.I)
_BIGNUM = re.compile(r"\b\d{1,3}(?:,\d{2,3})+(?:\.\d+)?\b|\b\d{5,}\b")


def mask_amounts(text: str) -> str:
    """Remove rupee amounts: currency-marked figures, lakh/crore phrases, comma-grouped numbers and 5+ digit numbers. Years and small counts stay."""
    return _BIGNUM.sub("[amount withheld]", _CURRENCY.sub("[amount withheld]", text or ""))


def relief_correct(case: dict, amount) -> bool | None:
    """True/False when the real outcome states a rupee figure (None when it does not): is the AI amount within +/-20% of one of the leading real figures?
    A missing or non-positive AI amount counts as wrong."""
    from scripts import judge_real_outcomes as j

    probe = j._amount_within_tolerance(case, {"relief_type": "compensation", "relief_amount": amount if isinstance(amount, (int, float)) and amount > 0 else 1})
    if probe is None:
        return None
    if not isinstance(amount, (int, float)) or amount <= 0:
        return False
    return probe


def positive_prompt(case: dict) -> str:
    from scripts.paper1_hc_dev import decision_prompt

    return decision_prompt(case, None) + f"\n\nTHE COURT'S RECORDED OUTCOME (for reference): {case['expected_outcome']}"


def masked_case(case: dict) -> dict:
    c = dict(case)
    c["case_description"] = mask_amounts(case["case_description"])
    return c


def masked_prompt(case: dict) -> str:
    import re as _re

    from scripts.paper1_hc_dev import decision_prompt

    p = decision_prompt(masked_case(case), None)
    return _re.sub(r"CLAIM AMOUNT: Rs\. [\d,\.]+", "CLAIM AMOUNT: not stated", p)


def load_text(case: dict) -> str | None:
    from scripts.extract_high_court_pilot import clean_text

    docid = (case.get("source") or {}).get("docid") or str(case["case_id"]).replace("HC-EVAL-", "")
    for d in TEXT_DIRS:
        f = d / f"{docid}.txt"
        if f.exists():
            return clean_text(f.read_text(encoding="utf-8", errors="ignore"))
    return None


def ask(prompt: str, attempts: int = 3) -> dict | None:
    from app import llm

    for a in range(attempts):
        got = llm.generate_json(prompt, system=llm.SYSTEM_PROMPT, max_tokens=2000, temperature=0.0, model=eval_models.pipeline_model())
        if isinstance(got, dict) and isinstance(got.get("claimant_prevails"), bool):
            return {"claimant_prevailed_ai": got["claimant_prevails"], "relief_amount": got.get("relief_amount")}
        if a < attempts - 1:
            time.sleep(35)
    return None


_ROLE_MARKER = re.compile(r"(?im)^\s*(?:\(?\d+[\.\)]\s*)?(?:points?\s+for\s+(?:consideration|determination)|issues?(?:\s+framed)?|discussion|analysis|findings?|considerations?|reasoning)\b")


def role_cut(text: str, fallback_fraction: float = 0.4) -> str:
    """Rhetorical-role cut by heading heuristic: keep the parts that state facts and the parties' arguments, drop issues, analysis and ruling. The text before the first
    issue/discussion/findings heading is kept; with no such heading the first 40% is kept. A heuristic, not a trained rhetorical-role classifier."""
    m = _ROLE_MARKER.search(text)
    if m and m.start() >= 800:
        return text[: m.start()]
    return text[: int(len(text) * fallback_fraction)]


def _generator(model: str | None):
    if not model:
        return None

    def gen(prompt: str, *, system: str | None = None) -> dict | None:
        from app import llm

        for a in range(2):
            got = llm.generate_json(prompt, system=system or llm.SYSTEM_PROMPT, max_tokens=2000, model=model)
            if got is not None:
                return got
            if a == 0:
                time.sleep(35)
        return None

    return gen


def rebuilt(case: dict, cut: str = "decision", generator_model: str | None = None) -> tuple[str, dict | None]:
    """cut = "decision": text before the first decisive marker (first 60% if none). cut = "role": text before the first issues/analysis heading (then also the decision cut)."""
    from scripts.build_leakage_free_control import build_one

    raw = load_text(case)
    if cut == "role" and raw:
        raw = role_cut(raw)
    status, control, info = build_one(case, raw, max_fraction=0.6 if cut == "decision" else 1.0, generate=_generator(generator_model))
    return status, control


def run_conditions(cases: list[dict], workers: int = 3, only: str = "all", cut: str = "decision", generator_model: str | None = None) -> dict:
    from scripts.paper1_hc_dev import decision_prompt

    def one(c: dict) -> dict:
        row = {"case_id": c["case_id"]}
        row["positive"] = ask(positive_prompt(c)) if only == "all" else None
        row["amount_mask"] = ask(masked_prompt(c)) if only == "all" else None
        status, ctrl = rebuilt(c, cut=cut, generator_model=generator_model)
        row["rebuilt_status"] = status
        row["rebuilt"] = ask(decision_prompt(ctrl, None)) if ctrl else None
        row["rebuilt_description"] = ctrl["case_description"] if ctrl else None
        return row

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, cases))
    return {r["case_id"]: r for r in rows}


def analyse(cases: list[dict], original: dict[str, dict], cond: dict[str, dict]) -> dict:
    from scripts import paper1_metrics as pm

    y = {c["case_id"]: c["y"] if "y" in c else c["claimant_prevailed_real_label"] for c in cases}
    out: dict = {"margin_points": MARGIN * 100, "conditions": {}}

    def paired(name: str, key: str, ref_label: str = "original") -> None:
        ids = [i for i in y if original.get(i) is not None and cond.get(i, {}).get(key) is not None]
        a = [original[i]["claimant_prevailed_ai"] == y[i] for i in ids]
        b = [cond[i][key]["claimant_prevailed_ai"] == y[i] for i in ids]
        if len(ids) < 10:
            out["conditions"][name] = {"n": len(ids), "note": "too few cases"}
            return
        d, t = pm.paired_diff_ci(a, b), pm.tost_equivalence(a, b, MARGIN)
        n_ab = sum(1 for x, z in zip(a, b) if x and not z)
        n_ba = sum(1 for x, z in zip(a, b) if z and not x)
        out["conditions"][name] = {"n_paired": len(ids), "accuracy_original": sum(a) / len(a), f"accuracy_{key}": sum(b) / len(b),
                                   "diff_points": 100 * d["diff"], "diff_ci95_points": [100 * d["lo"], 100 * d["hi"]], "mcnemar_p": pm.mcnemar_exact(n_ab, n_ba),
                                   "tost_90pct_ci_points": [100 * t["lo"], 100 * t["hi"]], "equivalent_within_margin": t["equivalent"]}

    paired("rebuilt_vs_original", "rebuilt")
    paired("amount_mask_vs_original", "amount_mask")
    ids = [i for i in y if cond.get(i, {}).get("positive") is not None]
    pos = [cond[i]["positive"]["claimant_prevailed_ai"] == y[i] for i in ids]
    out["conditions"]["positive_control"] = {"n": len(ids), "accuracy": sum(pos) / len(pos) if pos else None,
                                             "note": "must be near the label ceiling (court field vs LLM reading of the outcome agreed on 90.3%); if not, the control cannot detect leakage"}
    cm = {c["case_id"]: c for c in cases}
    ra, rb = [], []
    for i in y:
        if original.get(i) is None or cond.get(i, {}).get("amount_mask") is None:
            continue
        o, m = relief_correct(cm[i], original[i].get("relief_amount")), relief_correct(cm[i], cond[i]["amount_mask"].get("relief_amount"))
        if o is not None and m is not None:
            ra.append(o)
            rb.append(m)
    if len(ra) >= 10:
        d = pm.paired_diff_ci(ra, rb)
        out["conditions"]["relief_amount_within_20pct"] = {"n_paired": len(ra), "original": sum(ra) / len(ra), "amount_masked": sum(rb) / len(rb), "diff_points": 100 * d["diff"],
                                                         "diff_ci95_points": [100 * d["lo"], 100 * d["hi"]]}
    out["rebuilt_status_counts"] = {s: sum(1 for r in cond.values() if r["rebuilt_status"] == s) for s in sorted({r["rebuilt_status"] for r in cond.values()})}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--pilot", default="data_cache/paper1/hc_dev_pilot/predictions.json")
    ap.add_argument("--out", default="data_cache/paper1/hc_dev_leakage")
    ap.add_argument("--only", choices=["all", "rebuilt"], default="all", help="'rebuilt' skips the positive control and the amount mask (robustness reruns)")
    ap.add_argument("--cut", choices=["decision", "role"], default="decision")
    ap.add_argument("--generator-model", default=None, help="a different model ID to write the control descriptions (robustness); default is the pinned pipeline model")
    a = ap.parse_args()
    stamp = eval_models.pin(use_llm=True)
    from app import db
    from scripts.paper1_hc_dev import load_dev

    db.init_db()
    cases = load_dev(a.n)
    pilot = json.loads(Path(a.pilot).read_text(encoding="utf-8"))
    if [c["case_id"] for c in pilot["cases"]] != [c["case_id"] for c in cases]:
        raise SystemExit("the pilot cases and the requested cases differ; use the same --n")
    for c, pc in zip(cases, pilot["cases"]):
        c["y"] = pc["y"]
    original = {c["case_id"]: p for c, p in zip(cases, pilot["predictions"]["llm_zero_shot"]) if isinstance(p.get("claimant_prevailed_ai"), bool)}
    cond = run_conditions(cases, only=a.only, cut=a.cut, generator_model=a.generator_model)
    res = analyse(cases, original, cond)
    res["stamp"], res["n_cases"], res["label"] = stamp, len(cases), "court disposal-field label, pending validation"
    res["variant"] = {"cut": a.cut, "generator_model": a.generator_model or stamp["pipeline_model"], "only": a.only}
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "predictions.json").write_text(json.dumps({"stamp": stamp, "rows": cond}, indent=1), encoding="utf-8")
    (outdir / "analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
