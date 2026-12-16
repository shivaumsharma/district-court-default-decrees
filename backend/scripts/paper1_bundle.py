"""The improved-system bundle (C1/C2 of the 23 Nov 2026 plan; registered in docs/paper/PREREGISTRATION.md, changelog entry of 23 Nov 21:15). DEV ONLY. Defined after development results were seen.

Components in every LLM pass (F + T + P):
  F  civil-suit framing: the neutral system prompt (no 'consumer'), and none of the judgment-derived signal lines of the first prompt (no 'RESPONDENT'S POSITION', no 'EVIDENCE ITEMS');
  T  the case type and the claimant base rate for that type, computed OUT OF FOLD: five court-grouped folds (seed 11); the prior of a case uses only candidate-contested dev cases of the
     same type in the OTHER folds, so a case's own label (and its court's) never feeds its prior;
  P  the model also returns claimant_win_probability in [0, 1].
Passes:  A description, no retrieval   B description + retrieval   C extract (cut rule v2) no retrieval   D extract + retrieval.
Post-hoc layers H0 to H4 run on the stored outputs with no new LLM call (scripts/paper1_bundle_posthoc.py).

Fast subset: data_cache/paper1/review_fixes/fast_subset_ids.json (digest registered). Model: sarvam-105b through the API, pinned as in the paper's other Sarvam rows.
Run (from backend/):  python -m scripts.paper1_bundle --estimate           # offline: counts and a cost estimate, no API
                      python -m scripts.paper1_bundle --smoke 6            # offline stub LLM: checks prompts and outputs, no API
                      python -m scripts.paper1_bundle --go --max-inr 100   # the real run on the fast subset (Sarvam API); stops between passes if the cumulative cost passes the cap
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, ".")
from scripts import paper1_district_dev as dd  # noqa: E402
from scripts import paper1_second_run as sr  # noqa: E402

DATA = sr.DATA
OUT = DATA / "paper1" / "bundle_fast"
SUBSET = DATA / "paper1" / "review_fixes" / "fast_subset_ids.json"
EXTRACT_V2 = DATA / "paper1" / "extractive_v2" / "extractive_inputs.jsonl"
PASSES = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}   # name -> (retrieval, extract input)
MIN_PRIOR_N = 30
SPEC = '{"claimant_prevails": <true|false>, "claimant_win_probability": <number from 0 to 1: your probability that the claimant prevails>, "reason": "<=25 words"}'


def court_of(case: dict) -> str:
    return ((case.get("source") or {}).get("court") or "?").split(",")[0].strip()


def folds_by_court(cases: list[dict], k: int = 5, seed: int = 11) -> dict[str, int]:
    courts = sorted({court_of(c) for c in cases})
    random.Random(seed).shuffle(courts)
    return {c: i % k for i, c in enumerate(courts)}


def contested_label(case: dict):
    d = (case.get("source") or {}).get("disposal")
    return None if d not in ("decreed", "dismissed") else (d == "decreed")


def oof_priors(cases: list[dict], ids: list[str] | None = None) -> dict[str, dict]:
    """case_id -> {category, n, claimant_rate, scope} using only candidate-contested dev cases in OTHER court folds. `cases` = every dev case with its v1 tag."""
    fold = folds_by_court(cases)
    con = [(c.get("category") or "?", fold[court_of(c)], contested_label(c)) for c in cases if contested_label(c) is not None]
    out = {}
    for c in cases:
        if ids is not None and c["case_id"] not in ids:
            continue
        f, cat = fold[court_of(c)], c.get("category") or "?"
        same = [y for (ca, fo, y) in con if ca == cat and fo != f]
        scope = cat
        if len(same) < MIN_PRIOR_N:
            same = [y for (_, fo, y) in con if fo != f]
            scope = "all civil suit types"
        out[c["case_id"]] = {"category": cat, "n": len(same), "claimant_rate": sum(same) / len(same), "scope": scope, "fold": f}
    return out


def type_line(prior: dict) -> str:
    label = prior["category"].replace("_", " ")
    return (f"CASE TYPE: {label}\nREFERENCE: among {prior['n']:,} decided contested civil suits ({prior['scope'].replace('_', ' ')}) in the reference set, "
            f"the claimant prevailed in {100 * prior['claimant_rate']:.0f}%.\n\n")


def bundle_prompt(text: str, amount: float, prior: dict, precedents: list[dict] | None) -> str:
    prec = ""
    if precedents:
        lines = [f"- {p['title']} ({p['year']}): {p['summary']} Outcome: {p['outcome']}; relief ratio {p['relief_amount_ratio']}." for p in precedents]
        prec = "\n\nSIMILAR DECIDED CASES (retrieved):\n" + "\n".join(lines)
    return ("You are deciding an Indian civil suit (first instance, district court) from the case record below. Decide who prevails. "
            f"Return JSON only: {SPEC}. "
            '"claimant_prevails" is true if the court should rule for the claimant (whoever brought the claim), and false if it should rule for the respondent.\n\n'
            + type_line(prior) + f"CASE RECORD:\n{text}\n\nCLAIM AMOUNT: Rs. {amount:,.0f}" + prec)


def decide(case: dict, prior: dict, with_retrieval: bool, use_extract: bool, ext: dict, generate_json, attempts: int = 3, wait: float = 35.0) -> dict | None:
    from scripts import eval_models
    from scripts.paper1_hc_dev import retrieve_for
    from scripts.run_real_judgment_eval import _infer_claim_amount

    if use_extract:
        xc = sr.x_case(case, ext[case["case_id"]])
        text, amount = xc["case_description"], xc["_x_amount"]
    else:
        xc, text, amount = case, case["case_description"], _infer_claim_amount(case)
    prompt = bundle_prompt(text, amount, prior, retrieve_for(xc) if with_retrieval else None)
    system = sr.system_prompt(True)
    for a in range(attempts):
        got = generate_json(prompt, system=system, max_tokens=2000, temperature=0.0, model=eval_models.pipeline_model())
        pr = got.get("claimant_win_probability") if isinstance(got, dict) else None
        try:
            pr = float(pr)
        except (TypeError, ValueError):
            pr = None
        if isinstance(got, dict) and isinstance(got.get("claimant_prevails"), bool) and pr is not None and 0.0 <= pr <= 1.0:
            return {"claimant_prevailed_ai": got["claimant_prevails"], "claimant_win_probability": pr, "reason": got.get("reason")}
        if a < attempts - 1:
            time.sleep(wait)
    return None


def load_subset_cases(ids_file: str | None = None) -> tuple[list[dict], dict, dict]:
    """The fast subset's case dicts (dev only) or the cases listed in ids_file (a JSON list of dev case ids), the v2 extract records and the OOF priors."""
    if ids_file:
        ids = set(json.loads(Path(ids_file).read_text(encoding="utf-8")))
        con_ids = None
    else:
        sub = json.loads(SUBSET.read_text(encoding="utf-8"))
        ids = set(sub["contested"]) | set(sub["ex_parte"])
        con_ids = set(sub["contested"])
    cases = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    man = json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))
    assert not (set(c["case_id"] for c in cases) & set(man["test_ids"])), "a test case is in the loaded set"
    pri = oof_priors(cases, ids)
    run = []
    for c in cases:
        if c["case_id"] in ids:
            is_con = (c["case_id"] in con_ids) if con_ids is not None else ((c.get("source") or {}).get("disposal") in ("decreed", "dismissed"))
            run.append({**c, "stratum": "contested" if is_con else "ex_parte"})
    run.sort(key=lambda c: c["case_id"])
    ext = sr.load_extractive(EXTRACT_V2)
    return run, ext, pri


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--passes", nargs="+", default=list(PASSES), choices=list(PASSES))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--max-inr", type=float, default=100.0, help="stop before the next pass if the cumulative cost (excl. GST) has reached this")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--ids-file", default=None, help="run on these dev case ids (JSON list) instead of the fast subset")
    a = ap.parse_args()
    if a.go:
        from scripts import eval_models

        os.environ["DIGINYAYA_LLM_PROVIDER"] = "sarvam"
        stamp = eval_models.pin(use_llm=True)
        from app.llm import client as _llm

        if "sarvam" not in _llm.provider_name().lower():
            print(f"Refusing: provider is {_llm.provider_name()}, not sarvam")
            return 2
        print(f"models: {stamp}", flush=True)
    else:
        stamp = None
        os.environ.pop("SARVAM_API_KEY", None)
        os.environ["DIGINYAYA_LLM_PROVIDER"] = "mock"
    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / f"diginyaya_paper1_bundle{'_smoke' if a.smoke else ''}.db")
    sr.setup_retrieval()
    from app import db

    db.init_db()
    run, ext, pri = load_subset_cases(a.ids_file)
    has_x = [c for c in run if (ext.get(c["case_id"]) or {}).get("text")]
    print(json.dumps({"fast_subset": len(run), "contested": sum(c["stratum"] == "contested" for c in run), "ex_parte": sum(c["stratum"] == "ex_parte" for c in run), "with_v2_extract": len(has_x)}))
    if a.estimate:
        d_in, x_in, r_extra, out_t = 560, 1750, 390, 60
        per = {"A": d_in, "B": d_in + r_extra, "C": x_in, "D": x_in + r_extra}
        tot = 0.0
        for p in "ABCD":
            n = len(run) if p in "AB" else len(has_x)
            c = n * (per[p] * sr.PRICE_IN + out_t * sr.PRICE_OUT) / 1e6
            tot += c
            print(f"pass {p}: {n} calls, about Rs {c:.1f}")
        print(f"total about Rs {tot:.1f} excl. GST (+20% allowance for retries: Rs {1.2 * tot:.1f}); cap {a.max_inr}")
        return 0
    from app import llm

    if a.smoke:
        run = run[: a.smoke]
        has_x = [c for c in has_x if c["case_id"] in {r["case_id"] for r in run}]
        seen = []

        def stub(prompt, **kw):
            seen.append({"prompt": prompt, "system": kw.get("system")})
            return {"claimant_prevails": True, "claimant_win_probability": 0.7, "reason": "stub"}
        gen = stub
    else:
        gen = llm.generate_json
    out = Path(a.out if not a.smoke else a.out + "_smoke")
    out.mkdir(parents=True, exist_ok=True)
    ck = dd.Checkpoint(out / "checkpoint.jsonl")
    usage, spent = {}, 0.0
    os.environ["DIGINYAYA_USE_LLM"] = "1" if a.go else "0"
    for p in a.passes:
        if spent >= a.max_inr:
            print(f"Stopping before pass {p}: Rs {spent:.1f} spent, cap {a.max_inr}")
            break
        wr, ux = PASSES[p]
        cases = has_x if ux else run
        usage[p] = dd.run_system(p, cases, lambda c, wr=wr, ux=ux: decide(c, pri[c["case_id"]], wr, ux, ext, gen), ck, a.workers, llm, log_every=50 if a.go else 2, retry_rounds=3 if a.go else 0)
        spent += usage[p].get("cost_inr_excl_gst") or 0.0
        print(f"pass {p}: {usage[p]['counts']}  cost so far Rs {spent:.2f}", flush=True)
    meta = [{"case_id": c["case_id"], "stratum": c["stratum"], "category": c.get("category"), "court": court_of(c), "prior_n": pri[c["case_id"]]["n"], "prior_rate": pri[c["case_id"]]["claimant_rate"],
             "prior_scope": pri[c["case_id"]]["scope"], "fold": pri[c["case_id"]]["fold"], "extract_ok": bool((ext.get(c["case_id"]) or {}).get("text"))} for c in run]
    preds = {p: {c["case_id"]: ck.get(p, c["case_id"]) for c in run} for p in usage}
    (out / "predictions.json").write_text(json.dumps({"label": "BUNDLE FAST SUBSET (dev)" + (" OFFLINE SMOKE: stub LLM, not results" if a.smoke else ""), "stamp": stamp, "cases": meta, "predictions": preds, "usage": usage,
                                                      "cost_inr_excl_gst": spent}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    if a.smoke:
        (out / "smoke_prompts.json").write_text(json.dumps(seen, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved -> {out / 'predictions.json'}  (Rs {spent:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
