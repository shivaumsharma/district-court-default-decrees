"""R20 (docs/paper/PREREGISTRATION.md, entry 'R20', 10 Dec 2026): hint-only and party-swap-without-hint Sarvam arms.

  Arm h_dev  : hint-only prompt (case record and claim amount removed; the instruction text and the CASE TYPE / REFERENCE block kept) on the
               1,861 dev fully contested rows, with the clean case-type line as arm C of R18 built it. Fixes arm H's threshold.
  Arm h_ho   : the same hint-only prompt on the 1,966 H1+H2 fully contested rows, with the frozen held-out line (prior_for(predicted category, dev_priors())).
  Arm w_swap : the 577 held-out non-debt rows of S1, NO case-type line (as arm Z of R18), party words exchanged in the extract (S1's swap_text).

  python -X utf8 -m scripts.hint_swap_run plan                       (CPU; counts, prompt checks, cost estimate; no call)
  python -X utf8 -m scripts.hint_swap_run run --arm w_swap [--go]    (Sarvam; resumable; dry with the mock provider unless --go)
  python -X utf8 -m scripts.hint_swap_run analyse                    (CPU; the registered analyses)
Outputs: data_cache/paper1/r20/<arm>/checkpoint.jsonl, r20/r20_analysis.json, docs/paper/R20_RESULT.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import scripts.arms_run as ar  # noqa: E402
import scripts.h2_run_score as h2  # noqa: E402
import scripts.paper1_district_dev as dd  # noqa: E402
import scripts.paper1_second_run as sr  # noqa: E402
import scripts.swap_nondebt as sn  # noqa: E402
from scripts import paper1_bundle as pb  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402
from scripts.paper1_d6 import auc_weighted, boot_auc, swap_text  # noqa: E402
from scripts.paper_v3_analyses import diff_stats  # noqa: E402
from scripts.threshold_calibration import tune  # noqa: E402

DATA = h2.DATA
OUT = DATA / "paper1" / "r20"
ARMS = ("w_swap", "h_dev", "h_ho")
REPS = 10000
COST_GUARD_INR = 150.0
COST_PER_FULL_CALL = 0.0485   # measured on ~5,800-character records (S1); scaled by prompt length for the short hint-only prompts
NO_RECORD = "(No case record is provided for this case. Decide from the case type and the reference rate above.)"
MARGIN = 0.05


def hint_prompt(prior: dict) -> str:
    """The frozen prompt with the case record and the claim amount removed: same instruction text and the same CASE TYPE / REFERENCE block."""
    full = pb.bundle_prompt("@@RECORD@@", 0.0, prior, None)
    head = full.split("CASE RECORD:")[0]
    assert "CASE TYPE:" in head and "REFERENCE:" in head and "CLAIM AMOUNT" not in head
    return head + "CASE RECORD:\n" + NO_RECORD


def held_out_rows():
    hs, _L2, newx2, pcat2, rows2 = h2.rows_for(h2.DIR2, False)
    _hs, _L1, newx1, pcat1, rows1 = h2.rows_for(h2.DIR1, False)
    assert (len(rows1), len(rows2)) == (629, 1337), (len(rows1), len(rows2))
    pri = hs.dev_priors()
    out = []
    for tag, rr, pc in (("H1", rows1, pcat1), ("H2", rows2, pcat2)):
        for d in rr:
            out.append({"case_id": d["case_id"], "set": tag, "y": bool(d["y"]), "court": d["complex"], "cat": str(pc[d["case_id"]]), "prior": hs.prior_for(pc[d["case_id"]], pri)})
    return hs, out


def build(arm: str):
    """-> (cases, prompt_fn(case) -> str)"""
    if arm == "h_dev":
        ids = ar.dev_ids()
        pri = ar.clean_priors(ids)
        return [{"case_id": i} for i in ids], (lambda c: hint_prompt(pri[c["case_id"]]))
    if arm == "h_ho":
        _hs, rows = held_out_rows()
        by = {r["case_id"]: r for r in rows}
        return [{"case_id": r["case_id"]} for r in rows], (lambda c: hint_prompt(by[c["case_id"]]["prior"]))
    _hs, rows, counts = sn.build_rows()
    assert counts == sn.EXPECTED, counts
    ext = {r["id"]: {"case_id": r["id"], "text": r["text"], "method": "rule"} for r in rows}
    cases = [{"case_id": r["id"], "category": r["cat"], "source": {"court": r["court"], "disposal": None}, "case_description": r["text"],
              "state": "Andhra Pradesh / Telangana held-out"} for r in rows]

    def pf(c):
        xc = sr.x_case(c, ext[c["case_id"]])
        return ar.no_line_prompt(swap_text(xc["case_description"]), xc["_x_amount"])
    return cases, pf


def est_cost(n: int, prompt: str, system: str) -> float:
    typical = len(system) + 5800 + 400
    return n * COST_PER_FULL_CALL * min(1.0, (len(prompt) + len(system)) / typical)


def spent() -> float:
    f = OUT / "cost_ledger_r20.jsonl"
    return sum(json.loads(x).get("cost_inr", 0) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()) if f.exists() else 0.0


def cmd_plan() -> int:
    system = sr.system_prompt(True)
    total = 0.0
    for arm in ARMS:
        cases, pf = build(arm)
        p = pf(cases[0])
        e = est_cost(len(cases), p, system)
        total += e
        print(json.dumps({"arm": arm, "rows": len(cases), "prompt_chars": len(p), "system_chars": len(system), "has_case_type_line": "CASE TYPE" in p,
                          "has_case_record": ("CASE RECORD:\n" in p) and NO_RECORD not in p, "estimated_cost_inr": round(e, 1)}))
    print(json.dumps({"estimated_total_inr_excl_gst": round(total, 1), "guard": COST_GUARD_INR}))
    print("hint prompt example:\n" + hint_prompt({"category": "x", "n": 1, "claimant_rate": 0.5, "scope": "x"}))
    return 0


def cmd_run(a) -> int:
    from scripts import eval_models

    cases, pf = build(a.arm)
    system = sr.system_prompt(True)
    est = est_cost(len(cases), pf(cases[0]), system)
    print(json.dumps({"arm": a.arm, "rows": len(cases), "estimated_cost_inr": round(est, 1), "spent_so_far_inr": round(spent(), 1), "go": a.go}), flush=True)
    if spent() + est > COST_GUARD_INR:
        print(f"STOP: spent Rs {spent():.0f} + estimated Rs {est:.0f} exceeds the Rs {COST_GUARD_INR:.0f} guard")
        return 3
    if a.go:
        os.environ["DIGINYAYA_LLM_PROVIDER"] = "sarvam"
        eval_models.pin(use_llm=True)
        from app import llm

        gen = llm.generate_json
    else:
        os.environ["DIGINYAYA_LLM_PROVIDER"] = "mock"
        from app import llm

        gen = lambda p, **k: {"claimant_prevails": True, "claimant_win_probability": 0.6, "reason": "stub"}  # noqa: E731
    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_r20.db")
    sr.setup_retrieval()
    from app import db

    db.init_db()
    os.environ["DIGINYAYA_USE_LLM"] = "1" if a.go else "0"
    d = OUT / (a.arm if a.go else a.arm + "_dry")
    d.mkdir(parents=True, exist_ok=True)
    ck = dd.Checkpoint(d / "checkpoint.jsonl")

    def one(c):
        prompt = pf(c)
        for k in range(3):
            got = gen(prompt, system=system, max_tokens=2000, temperature=0.0, model=eval_models.pipeline_model())
            try:
                p = float(got.get("claimant_win_probability")) if isinstance(got, dict) else None
            except (TypeError, ValueError):
                p = None
            if isinstance(got, dict) and isinstance(got.get("claimant_prevails"), bool) and p is not None and 0.0 <= p <= 1.0:
                return {"claimant_prevailed_ai": got["claimant_prevails"], "claimant_win_probability": p, "reason": got.get("reason")}
            if k < 2:
                time.sleep(35)
        return None

    usage = dd.run_system(a.arm, cases, one, ck, a.workers, llm, log_every=100 if a.go else 50, retry_rounds=3 if a.go else 0)
    cost = usage.get("cost_inr_excl_gst") or 0.0
    if a.go:
        with (OUT / "cost_ledger_r20.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"arm": a.arm, "cost_inr": cost, "t": time.time()}) + "\n")
    print(json.dumps({"arm": a.arm, "cost_inr_excl_gst": cost}), flush=True)
    return 0


def load_arm(arm: str, base: Path = OUT) -> dict:
    ck = dd.Checkpoint(base / arm / "checkpoint.jsonl")
    return {cid: pred for (name, cid), pred in ck.done.items() if name == arm}


def f3(x) -> str:
    return f"{x:+.3f}"


def cmd_analyse() -> int:
    res: dict = {}
    hs, _L, _n, _p, _r = h2.rows_for(h2.DIR2, False)
    enc, ctm, thr_old, _ = hs.dev_fits()
    # ----- arm H
    hd, hh = load_arm("h_dev"), load_arm("h_ho")
    ids = ar.dev_ids()
    import scripts.paper1_review_fixes as rf
    v, ctx = rf.load_view("v1")
    con = [r for r in v if r["ending"] in rf.an.CONTESTED]
    ymap = {r["case_id"]: bool(r["y"]) for r in con}
    L = ["# R20: hint-only (arm H) and party swap without the hint (arm W) (entry R20; sarvam-105b)", ""]
    if len(hd) == len(ids) and len(hh) == 1966:
        yd = np.array([ymap[i] for i in ids])
        p_hd = np.array([hd[i]["claimant_win_probability"] for i in ids])
        thr_h, best_h = tune(yd, p_hd)
        _hs, rows = held_out_rows()
        ck = {"H1": dd.Checkpoint(h2.OUT1 / "chh2_checkpoint.jsonl"), "H2": dd.Checkpoint(h2.OUT2 / "chh2_checkpoint.jsonl")}
        R = []
        for r in rows:
            X = enc.transform(np.array([[r["cat"]]]))
            R.append({"set": r["set"], "y": r["y"], "court": r["court"], "old": float(ck[r["set"]].get("C", r["case_id"])["claimant_win_probability"]),
                      "new": float(hh[r["case_id"]]["claimant_win_probability"]), "ctb": bool(ctm.predict(X)[0]), "ct": float(ctm.predict_proba(X)[:, 1][0])})

        def block(rr):
            y = np.array([r["y"] for r in rr]); courts = [r["court"] for r in rr]
            ctb = np.array([r["ctb"] for r in rr]); old_b = np.array([r["old"] > thr_old for r in rr]); new_b = np.array([r["new"] > thr_h for r in rr])
            bt = Boot(courts, reps=REPS)
            m_old, m_new, m_ct = bt.mcc(y, old_b), bt.mcc(y, new_b), bt.mcc(y, ctb)
            au = lambda a_: float(auc_weighted(y, a_, np.ones(len(y))))  # noqa: E731
            return {"n": len(rr), "clusters": len(set(courts)), "mcc_hint_only": mcc1(y, new_b), "mcc_frozen_prompt": mcc1(y, old_b), "mcc_case_type": mcc1(y, ctb),
                    "frozen_minus_hint": diff_stats(m_old - m_new, mcc1(y, old_b) - mcc1(y, new_b)), "hint_minus_case_type": diff_stats(m_new - m_ct, mcc1(y, new_b) - mcc1(y, ctb)),
                    "agreement_hint_with_case_type": float(np.mean(new_b == ctb)), "agreement_frozen_with_case_type": float(np.mean(old_b == ctb)),
                    "auroc": {"hint_only": au(np.array([r["new"] for r in rr])), "frozen": au(np.array([r["old"] for r in rr])), "case_type": au(np.array([r["ct"] for r in rr]))}}
        H = {"threshold_h": thr_h, "dev_mcc_at_tuned": best_h, "H1+H2": block(R), "H1": block([r for r in R if r["set"] == "H1"]), "H2": block([r for r in R if r["set"] == "H2"])}
        d = H["H1+H2"]["frozen_minus_hint"]
        lo, hi = d["ci95"]
        H["reading"] = {"rule": "text adds nothing measurable beyond the hint iff the 95% interval of frozen-minus-hint lies inside +/-0.05; adds something iff its lower limit is above +0.05; else inconclusive",
                        "inside_margin": bool(lo > -MARGIN and hi < MARGIN), "text_adds_something": bool(lo > MARGIN), "interval": [lo, hi]}
        res["hint_only"] = H
        e = H["H1+H2"]
        L += [f"## Arm H: hint-only (dev-tuned threshold {thr_h:.2f}, dev MCC {f3(best_h)})", ""]
        for k in ("H1+H2", "H1", "H2"):
            e = H[k]; a_, b_ = e["frozen_minus_hint"], e["hint_minus_case_type"]
            L.append(f"* {k} (n {e['n']}): MCC hint-only {f3(e['mcc_hint_only'])}, frozen prompt {f3(e['mcc_frozen_prompt'])}, case type {f3(e['mcc_case_type'])}; frozen minus hint-only {f3(a_['diff'])} ({f3(a_['ci95'][0])} to {f3(a_['ci95'][1])}); hint-only minus case type {f3(b_['diff'])} ({f3(b_['ci95'][0])} to {f3(b_['ci95'][1])}); hint-only agrees with case type on {100 * e['agreement_hint_with_case_type']:.1f}% of rows (frozen prompt {100 * e['agreement_frozen_with_case_type']:.1f}%); AUROC hint-only {e['auroc']['hint_only']:.3f}, frozen {e['auroc']['frozen']:.3f}, case type {e['auroc']['case_type']:.3f}.")
        r = H["reading"]
        L += ["", f"**Registered reading rule (H, pooled):** frozen minus hint-only interval {f3(lo)} to {f3(hi)}: inside the +/-0.05 margin: {r['inside_margin']}; text adds something (lower limit above +0.05): {r['text_adds_something']}.", ""]
    else:
        res["hint_only"] = f"incomplete (dev {len(hd)} of {len(ids)}, held-out {len(hh)} of 1966)"
        L += [f"Arm H: {res['hint_only']}", ""]
    # ----- arm W
    sw = load_arm("w_swap")
    _hs2, rows, counts = sn.build_rows()
    assert counts == sn.EXPECTED
    zd = ar.load_arm("z_dev"); zh = ar.load_arm("z_ho")
    yz = np.array([ymap[i] for i in ids])
    thr_z, _b = tune(yz, np.array([zd[i]["claimant_win_probability"] for i in ids]))
    if len(sw) == len(rows):
        for r in rows:
            X = enc.transform(np.array([[str(r["cat"])]]))
            r["ctb"] = bool(ctm.predict(X)[0])
            r["un"] = float(zh[r["id"]]["claimant_win_probability"]); r["sw"] = float(sw[r["id"]]["claimant_win_probability"])

        def wblock(rr):
            y = np.array([r["y"] for r in rr]); courts = [r["court"] for r in rr]
            ctb = np.array([r["ctb"] for r in rr]); un = np.array([r["un"] > thr_z for r in rr]); sp = np.array([(1 - r["sw"]) > thr_z for r in rr])
            bt = Boot(courts, reps=REPS)
            mu, ms, mc = bt.mcc(y, un), bt.mcc(y, sp), bt.mcc(y, ctb)
            au = lambda a_: float(auc_weighted(y, a_, np.ones(len(y))))  # noqa: E731
            return {"n": len(rr), "clusters": len(set(courts)), "mcc_unswapped_no_line": mcc1(y, un), "mcc_swapped_no_line_mapped_back": mcc1(y, sp), "mcc_case_type": mcc1(y, ctb),
                    "unswapped_minus_case_type": diff_stats(mu - mc, mcc1(y, un) - mcc1(y, ctb)), "swapped_minus_case_type": diff_stats(ms - mc, mcc1(y, sp) - mcc1(y, ctb)),
                    "swapped_minus_unswapped": {"diff": mcc1(y, sp) - mcc1(y, un), "ci95": ci(ms - mu)}, "answer_unchanged_share": float(np.mean(un == sp)),
                    "auroc": {"unswapped": au(np.array([r["un"] for r in rr])), "swapped_mapped_back": au(np.array([1 - r["sw"] for r in rr]))}}
        W = {"threshold": thr_z, "pooled": wblock(rows), "H1": wblock([r for r in rows if r["set"] == "H1"]), "H2": wblock([r for r in rows if r["set"] == "H2"])}
        lo = W["pooled"]["swapped_minus_case_type"]["ci95"][0]
        W["reading"] = {"rule": "the no-line gain survives the swap iff the lower 95% limit of swapped mapped-back minus case type (pooled) is above zero", "survives": bool(lo > 0), "lower_limit": lo}
        res["swap_no_hint"] = W
        L += [f"## Arm W: party swap without the hint (arm Z threshold {thr_z:.2f}; swapped probability mapped back as 1 minus p)", ""]
        for k in ("pooled", "H1", "H2"):
            e = W[k]; a_, b_, c_ = e["unswapped_minus_case_type"], e["swapped_minus_case_type"], e["swapped_minus_unswapped"]
            L.append(f"* {k} (n {e['n']}): MCC unswapped no-line {f3(e['mcc_unswapped_no_line'])}, swapped no-line {f3(e['mcc_swapped_no_line_mapped_back'])}, case type {f3(e['mcc_case_type'])}; unswapped minus case type {f3(a_['diff'])} ({f3(a_['ci95'][0])} to {f3(a_['ci95'][1])}); swapped minus case type {f3(b_['diff'])} ({f3(b_['ci95'][0])} to {f3(b_['ci95'][1])}); swapped minus unswapped {f3(c_['diff'])} ({f3(c_['ci95'][0])} to {f3(c_['ci95'][1])}); answer unchanged by the swap on {100 * e['answer_unchanged_share']:.1f}% of rows; AUROC unswapped {e['auroc']['unswapped']:.3f}, swapped {e['auroc']['swapped_mapped_back']:.3f}.")
        L += ["", f"**Registered reading rule (W, pooled):** lower limit of swapped minus case type {f3(lo)} -> the no-line gain {'SURVIVES' if lo > 0 else 'DOES NOT SURVIVE'} the swap.", "",
              "Caveats stated in advance: swapped text is not a natural judgment; a failure shows dependence on the party words, not that the model reads nothing."]
    else:
        res["swap_no_hint"] = f"incomplete ({len(sw)} of {len(rows)})"
        L += [f"Arm W: {res['swap_no_hint']}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "r20_analysis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (h2.ROOT / "docs" / "paper" / "R20_RESULT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=ARMS, required=True)
    r.add_argument("--workers", type=int, default=5)
    r.add_argument("--go", action="store_true")
    sub.add_parser("analyse")
    a = ap.parse_args()
    return {"plan": lambda: cmd_plan(), "run": lambda: cmd_run(a), "analyse": lambda: cmd_analyse()}[a.cmd]()


if __name__ == "__main__":
    raise SystemExit(main())
