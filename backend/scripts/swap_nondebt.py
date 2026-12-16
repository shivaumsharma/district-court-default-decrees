"""S1 (docs/paper/PREREGISTRATION.md, entry 'S1', 30 Nov 2026): party-swap test of the held-out non-debt result.

  python -X utf8 -m scripts.swap_nondebt plan                 (CPU; lists the 577 rows, stops if the counts are not H1 193 and H2 384)
  python -X utf8 -m scripts.swap_nondebt run [--workers 5]    (Sarvam; resumable; dry with DIGINYAYA_LLM_PROVIDER=mock unless --go)
  python -X utf8 -m scripts.swap_nondebt analyse              (CPU only)

Rows: the fully contested H1 and H2 rows outside debt recovery that the frozen prompt answered (Table 3 of the paper).
Condition: the frozen H1/H2 prompt with the party words exchanged in the extract and the reference claimant rate inverted (as D6c, scripts.paper1_d6).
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
import scripts.h2_run_score as h2  # noqa: E402
import scripts.paper1_district_dev as dd  # noqa: E402
import scripts.paper1_second_run as sr  # noqa: E402
from scripts import paper1_bundle as pb  # noqa: E402
from scripts.paper1_d6 import auc_weighted, boot_auc, swap_text  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402
from scripts.paper_v3_analyses import diff_stats  # noqa: E402

DATA = h2.DATA
OUT = DATA / "paper1" / "swap_nondebt"
CK = OUT / "checkpoint.jsonl"
SYSTEM = "S1_swap"
DEBT = h2.DEBT
REPS = 10000
COST_GUARD_INR = 60.0
EXPECTED = {"H1": 193, "H2": 384}


def build_rows():
    """The 577 rows (id, set, court, category, y, stored unswapped probability and answer), plus the extracts and priors needed to build the prompts."""
    hs, L2, newx2, pcat2, rows2 = h2.rows_for(h2.DIR2, False)
    _hs, L1, newx1, pcat1, rows1 = h2.rows_for(h2.DIR1, False)
    ck1 = dd.Checkpoint(h2.OUT1 / "chh2_checkpoint.jsonl")
    ck2 = dd.Checkpoint(h2.OUT2 / "chh2_checkpoint.jsonl")
    pri = hs.dev_priors()
    rows = []
    for tag, rr, newx, pcat, ck in (("H1", rows1, newx1, pcat1, ck1), ("H2", rows2, newx2, pcat2, ck2)):
        for d in rr:
            cat = pcat[d["case_id"]]
            if cat == DEBT:
                continue
            z = ck.get("C", d["case_id"])
            if not (isinstance(z, dict) and z.get("claimant_win_probability") is not None):
                continue
            rows.append({"id": d["case_id"], "set": tag, "court": d["complex"], "cat": cat, "y": bool(d["y"]), "z": float(z["claimant_win_probability"]), "zb": bool(z["claimant_prevailed_ai"]),
                         "text": newx[d["case_id"]] or "", "prior": hs.prior_for(cat, pri)})
    counts = {t: sum(1 for r in rows if r["set"] == t) for t in EXPECTED}
    return hs, rows, counts


def cmd_plan() -> int:
    _hs, rows, counts = build_rows()
    print(json.dumps({"rows": len(rows), "by_set": counts, "expected": EXPECTED}))
    if counts != EXPECTED:
        print("STOP: the row counts differ from the registered Table 3 set (H1 193, H2 384)")
        return 3
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ids.json").write_text(json.dumps([r["id"] for r in rows]), encoding="utf-8")
    return 0


def cmd_run(a) -> int:
    from scripts import eval_models

    hs, rows, counts = build_rows()
    if counts != EXPECTED:
        print(f"STOP: row counts {counts} differ from {EXPECTED}")
        return 3
    est = len(rows) * 0.045
    print(json.dumps({"rows": len(rows), "estimated_cost_inr": round(est, 1), "go": a.go}), flush=True)
    if est > COST_GUARD_INR:
        print(f"STOP: estimated Rs {est:.0f} exceeds the Rs {COST_GUARD_INR:.0f} guard")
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
    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_s1.db")
    sr.setup_retrieval()
    from app import db

    db.init_db()
    os.environ["DIGINYAYA_USE_LLM"] = "1" if a.go else "0"
    OUT.mkdir(parents=True, exist_ok=True)
    ck = dd.Checkpoint(CK if a.go else OUT / "dry_checkpoint.jsonl")
    ext = {r["id"]: {"case_id": r["id"], "text": r["text"], "method": "rule"} for r in rows}
    byid = {r["id"]: r for r in rows}
    cases = [{"case_id": r["id"], "category": r["cat"], "source": {"court": r["court"], "disposal": None}, "case_description": r["text"], "state": "Andhra Pradesh / Telangana held-out"} for r in rows]
    system = sr.system_prompt(True)

    def one(c):
        r = byid[c["case_id"]]
        xc = sr.x_case(c, ext[c["case_id"]])
        sw_prior = dict(r["prior"], claimant_rate=1 - r["prior"]["claimant_rate"])
        prompt = pb.bundle_prompt(swap_text(xc["case_description"]), xc["_x_amount"], sw_prior, None)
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

    usage = dd.run_system(SYSTEM, cases, one, ck, a.workers, llm, log_every=50 if a.go else 20, retry_rounds=3 if a.go else 0)
    (OUT / ("run.json" if a.go else "dry_run.json")).write_text(json.dumps({"rows": len(rows), "cost_inr_excl_gst": usage.get("cost_inr_excl_gst"), "usage": {k: v for k, v in usage.items() if isinstance(v, (int, float, str))}}), encoding="utf-8")
    print(json.dumps({"cost_inr_excl_gst": usage.get("cost_inr_excl_gst")}), flush=True)
    return 0


def cmd_analyse() -> int:
    hs, rows, counts = build_rows()
    assert counts == EXPECTED, counts
    enc, ctm, thr, _ = hs.dev_fits()
    ck = dd.Checkpoint(CK)
    for r in rows:
        r["ctb"] = bool(ctm.predict(enc.transform(np.array([[str(r["cat"])]])))[0])
        r["ct"] = float(ctm.predict_proba(enc.transform(np.array([[str(r["cat"])]])))[:, 1][0])
        s = ck.get(SYSTEM, r["id"])
        r["sw"] = float(s["claimant_win_probability"]) if isinstance(s, dict) else None
    n_missing = sum(1 for r in rows if r["sw"] is None)

    def block(R):
        """Rows with a swapped answer. A missing swapped answer is reported, not imputed (the primary row set is the answered rows)."""
        R = [r for r in R if r["sw"] is not None]
        y = np.array([r["y"] for r in R])
        courts = [r["court"] for r in R]
        orig = np.array([r["z"] > thr for r in R])
        swp = np.array([(1 - r["sw"]) > thr for r in R])
        base = np.array([r["ctb"] for r in R])
        bt = Boot(courts, reps=REPS)
        mo, ms, mb = bt.mcc(y, orig), bt.mcc(y, swp), bt.mcc(y, base)
        out = {"n": len(R), "clusters": len(set(courts)), "claimant_rate": float(y.mean()),
               "mcc_unswapped": mcc1(y, orig), "mcc_unswapped_ci95": ci(mo), "mcc_swapped_mapped_back": mcc1(y, swp), "mcc_swapped_ci95": ci(ms), "mcc_case_type": mcc1(y, base),
               "unswapped_minus_case_type": diff_stats(mo - mb, mcc1(y, orig) - mcc1(y, base)),
               "swapped_minus_case_type": diff_stats(ms - mb, mcc1(y, swp) - mcc1(y, base)),
               "swapped_minus_unswapped": {"diff": mcc1(y, swp) - mcc1(y, orig), "ci95": ci(ms - mo)},
               "answer_unchanged_share": float(np.mean(orig == swp)),
               "boolean_consistent_share": float(np.mean([r["zb"] != bool(ck.get(SYSTEM, r["id"])["claimant_prevailed_ai"]) for r in R])),
               "predicted_claimant_share_unswapped": float(orig.mean()), "predicted_claimant_share_swapped_mapped_back": float(swp.mean())}
        z = np.array([r["z"] for r in R]); s = np.array([1 - r["sw"] for r in R]); ct = np.array([r["ct"] for r in R])
        bz, bs, bc = (boot_auc(y, v, courts, reps=REPS) for v in (z, s, ct))
        au = lambda v: float(auc_weighted(y, v, np.ones(len(y))))  # noqa: E731
        out["auroc"] = {"unswapped": {"auroc": au(z), "ci95": ci(bz)}, "swapped_mapped_back": {"auroc": au(s), "ci95": ci(bs)}, "case_type": {"auroc": au(ct), "ci95": ci(bc)},
                        "swapped_minus_case_type": {"diff": au(s) - au(ct), "ci95": ci(bs - bc)}, "unswapped_minus_case_type": {"diff": au(z) - au(ct), "ci95": ci(bz - bc)}, "swapped_minus_unswapped": {"diff": au(s) - au(z), "ci95": ci(bs - bz)}}
        return out

    res = {"threshold": thr, "planned_rows": len(rows), "rows_without_swapped_answer": n_missing, "pooled": block(rows), "H1": block([r for r in rows if r["set"] == "H1"]), "H2": block([r for r in rows if r["set"] == "H2"])}
    lo = res["pooled"]["swapped_minus_case_type"]["ci95"][0]
    res["reading"] = {"rule": "survives if the lower 95% limit of (swapped mapped-back MCC minus case type MCC) on the pooled rows is above zero", "survives": bool(lo > 0), "lower_limit": lo}
    (OUT / "s1_analysis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    f3 = lambda x: f"{x:+.3f}"  # noqa: E731
    L = ["# S1: party-swap test of the held-out non-debt result (sarvam-105b, frozen H1/H2 prompt; entry S1 of the registration)", "",
         f"Planned rows {len(rows)}; without a swapped answer {n_missing}. Dev threshold {thr:.2f} (answer claimant if the claimant probability is above it; swapped probability mapped back as 1 minus p).", ""]
    for k in ("pooled", "H1", "H2"):
        d = res[k]
        a, b, c = d["unswapped_minus_case_type"], d["swapped_minus_case_type"], d["swapped_minus_unswapped"]
        L += [f"## {k} (n {d['n']}, {d['clusters']} courts, claimant rate {100 * d['claimant_rate']:.1f}%)", "",
              f"* MCC unswapped {f3(d['mcc_unswapped'])} ({f3(d['mcc_unswapped_ci95'][0])} to {f3(d['mcc_unswapped_ci95'][1])}); swapped mapped back {f3(d['mcc_swapped_mapped_back'])} ({f3(d['mcc_swapped_ci95'][0])} to {f3(d['mcc_swapped_ci95'][1])}); case type {f3(d['mcc_case_type'])}.",
              f"* Unswapped minus case type {f3(a['diff'])} ({f3(a['ci95'][0])} to {f3(a['ci95'][1])}); swapped minus case type {f3(b['diff'])} ({f3(b['ci95'][0])} to {f3(b['ci95'][1])}); swapped minus unswapped {f3(c['diff'])} ({f3(c['ci95'][0])} to {f3(c['ci95'][1])}).",
              f"* Thresholded answer unchanged by the swap on {100 * d['answer_unchanged_share']:.1f}% of rows; the model's own yes/no is consistent (negated) on {100 * d['boolean_consistent_share']:.1f}%; predicted-claimant share {100 * d['predicted_claimant_share_unswapped']:.1f}% unswapped, {100 * d['predicted_claimant_share_swapped_mapped_back']:.1f}% swapped.",
              "* AUROC: " + "; ".join(f"{n} {v['auroc']:.3f} ({v['ci95'][0]:.3f} to {v['ci95'][1]:.3f})" for n, v in d["auroc"].items() if "auroc" in v) + ". Differences: " + "; ".join(f"{n} {f3(v['diff'])} ({f3(v['ci95'][0])} to {f3(v['ci95'][1])})" for n, v in d["auroc"].items() if "diff" in v) + ".", ""]
    L += [f"**Registered reading rule:** the gain survives the swap iff the lower limit of swapped-minus-case-type MCC (pooled) is above zero: lower limit {f3(lo)} -> {'SURVIVES' if lo > 0 else 'DOES NOT SURVIVE'}.", "",
          "Caveat: swapped text is not a natural judgment; a failure shows dependence on the party words, not that the model reads nothing."]
    Path(h2.ROOT / "docs" / "paper" / "S1_RESULT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=5)
    r.add_argument("--go", action="store_true")
    sub.add_parser("analyse")
    a = ap.parse_args()
    return {"plan": lambda: cmd_plan(), "run": lambda: cmd_run(a), "analyse": lambda: cmd_analyse()}[a.cmd]()


if __name__ == "__main__":
    raise SystemExit(main())
