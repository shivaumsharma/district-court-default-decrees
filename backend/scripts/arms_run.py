"""R18 (docs/paper/PREREGISTRATION.md, entry 'R18', 1 Dec 2026): two Sarvam arms.

  Arm z_dev : frozen prompt WITHOUT the 'CASE TYPE / REFERENCE' block, on the 1,861 dev fully contested rows (fixes the arm's threshold).
  Arm z_ho  : the same no-line prompt on the 1,966 H1+H2 fully contested rows with an extract (scored once).
  Arm c_dev : frozen prompt WITH a clean case-type line (category predicted out of fold from the pre-reasoning extract; rate from other court folds) on the 1,861 dev rows.

  python -X utf8 -m scripts.arms_run plan                      (CPU; counts and a prompt check, no call)
  python -X utf8 -m scripts.arms_run run --arm z_dev [--go]    (Sarvam; resumable; dry with the mock provider unless --go)
  python -X utf8 -m scripts.arms_run analyse                   (CPU; the registered analyses)
Outputs: data_cache/paper1/arms/<arm>/checkpoint.jsonl, arms/r18_analysis.json, docs/paper/R18_RESULT.md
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
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper1_district_dev as dd  # noqa: E402
import scripts.paper1_review_fixes as rf  # noqa: E402
import scripts.paper1_second_run as sr  # noqa: E402
from scripts import paper1_bundle as pb  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402
from scripts.paper_v3_analyses import diff_stats  # noqa: E402
from scripts.threshold_calibration import tune  # noqa: E402

DATA = h2.DATA
OUT = DATA / "paper1" / "arms"
ARMS = ("z_dev", "z_ho", "c_dev")
DEBT = h2.DEBT
REPS = 10000
COST_GUARD_INR = 300.0
DUMMY = {"category": "x", "n": 1, "claimant_rate": 0.5, "scope": "x"}


def no_line_prompt(text: str, amount: float) -> str:
    p = pb.bundle_prompt(text, amount, DUMMY, None).replace(pb.type_line(DUMMY), "")
    assert "CASE TYPE" not in p and "REFERENCE:" not in p
    return p


def dev_ids() -> list[str]:
    probs = d6.load_probs()
    reg = set(json.loads((d6.OUT / "registered_view_ids.json").read_text(encoding="utf-8")))
    v, _ctx = rf.load_view("v1")
    con = {r["case_id"] for r in v if r["ending"] in rf.an.CONTESTED}
    ids = sorted(i for i in d6.fully_contested_ids() if i in reg and i in probs and i in con)
    assert len(ids) == 1861, len(ids)
    return ids


def clean_priors(ids: list[str]) -> dict:
    """Arm C: per dev row, the case-type line as H1 and H2 built it (predicted category; rate from OTHER court folds with that category)."""
    sup, an = rf.sup, rf.an
    v, ctx = rf.load_view("v1")
    folds = np.array(ctx["folds"])
    idx = [i for i, r in enumerate(v) if r["ending"] in an.CONTESTED]
    con = [v[i] for i in idx]
    pc = sup.pre_decision_categories(con, folds[idx])
    cases = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    fold = pb.folds_by_court(cases)
    pool = [(c.get("category") or "?", fold[pb.court_of(c)], pb.contested_label(c)) for c in cases if pb.contested_label(c) is not None]
    by_id = {c["case_id"]: c for c in cases}
    out = {}
    for i in ids:
        f = fold[pb.court_of(by_id[i])]
        cat = pc.get(i, "?")
        same = [y for (ca, fo, y) in pool if ca == cat and fo != f]
        scope = cat
        if len(same) < pb.MIN_PRIOR_N:
            same = [y for (_, fo, y) in pool if fo != f]
            scope = "all civil suit types"
        out[i] = {"category": cat, "n": len(same), "claimant_rate": sum(same) / len(same), "scope": scope}
    return out


def build_cases(arm: str):
    """-> (cases, text_amount_fn(case) -> (text, amount), prior_fn(case) -> prior or None)"""
    if arm in ("z_dev", "c_dev"):
        ids = dev_ids()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "_dev_ids.json").write_text(json.dumps(ids), encoding="utf-8")
        run, ext, _pri = pb.load_subset_cases(str(OUT / "_dev_ids.json"))
        pri_clean = clean_priors(ids) if arm == "c_dev" else None
        byid = {c["case_id"]: c for c in run}
        assert set(byid) == set(ids)

        def ta(c):
            xc = sr.x_case(c, ext[c["case_id"]])
            return xc["case_description"], xc["_x_amount"]
        return [byid[i] for i in ids], ta, (lambda c: pri_clean[c["case_id"]]) if pri_clean else None
    hs, _L2, newx2, pcat2, rows2 = h2.rows_for(h2.DIR2, False)
    _hs, _L1, newx1, pcat1, rows1 = h2.rows_for(h2.DIR1, False)
    assert (len(rows1), len(rows2)) == (629, 1337), (len(rows1), len(rows2))
    cases, ext = [], {}
    for tag, rr, newx in (("H1", rows1, newx1), ("H2", rows2, newx2)):
        for d in rr:
            cases.append({"case_id": d["case_id"], "category": "x", "source": {"court": d["complex"], "disposal": d["v1"]}, "case_description": newx[d["case_id"]] or "", "state": "Andhra Pradesh / Telangana held-out", "_set": tag})
            ext[d["case_id"]] = {"case_id": d["case_id"], "text": newx[d["case_id"]] or "", "method": "rule"}

    def ta(c):
        xc = sr.x_case(c, ext[c["case_id"]])
        return xc["case_description"], xc["_x_amount"]
    return cases, ta, None


def cmd_plan() -> int:
    for arm in ARMS:
        cases, ta, pf = build_cases(arm)
        c = cases[0]
        text, amount = ta(c)
        prompt = no_line_prompt(text, amount) if pf is None else pb.bundle_prompt(text, amount, pf(c), None)
        print(json.dumps({"arm": arm, "rows": len(cases), "has_case_type_line": "CASE TYPE" in prompt, "first_prompt_chars": len(prompt)}))
        if pf is not None:
            print("   clean line example:", pb.type_line(pf(c)).strip().replace("\n", " | "))
    return 0


def cmd_run(a) -> int:
    from scripts import eval_models

    cases, ta, pf = build_cases(a.arm)
    est = len(cases) * 0.0485
    print(json.dumps({"arm": a.arm, "rows": len(cases), "estimated_cost_inr": round(est, 1), "go": a.go}), flush=True)
    done_cost = sum(json.loads(x).get("cost_inr", 0) for x in (OUT / "cost_ledger_arms.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()) if (OUT / "cost_ledger_arms.jsonl").exists() else 0.0
    if done_cost + est > COST_GUARD_INR:
        print(f"STOP: spent Rs {done_cost:.0f} + estimated Rs {est:.0f} exceeds the Rs {COST_GUARD_INR:.0f} guard")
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
    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_r18.db")
    sr.setup_retrieval()
    from app import db

    db.init_db()
    os.environ["DIGINYAYA_USE_LLM"] = "1" if a.go else "0"
    d = OUT / (a.arm if a.go else a.arm + "_dry")
    d.mkdir(parents=True, exist_ok=True)
    ck = dd.Checkpoint(d / "checkpoint.jsonl")
    system = sr.system_prompt(True)

    def one(c):
        text, amount = ta(c)
        prompt = no_line_prompt(text, amount) if pf is None else pb.bundle_prompt(text, amount, pf(c), None)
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
        with (OUT / "cost_ledger_arms.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"arm": a.arm, "cost_inr": cost, "t": time.time()}) + "\n")
    print(json.dumps({"arm": a.arm, "cost_inr_excl_gst": cost}), flush=True)
    return 0


def load_arm(arm: str) -> dict:
    ck = dd.Checkpoint(OUT / arm / "checkpoint.jsonl")
    return {cid: pred for (name, cid), pred in ck.done.items() if name == arm}


def cmd_analyse() -> int:
    from sklearn.linear_model import LogisticRegression  # noqa: F401

    hs, _L2, newx2, pcat2, rows2 = h2.rows_for(h2.DIR2, False)
    _hs, _L1, newx1, pcat1, rows1 = h2.rows_for(h2.DIR1, False)
    enc, ctm, thr_old, _ = hs.dev_fits()
    res = {"old_prompt_threshold": thr_old}
    # ---- dev
    ids = dev_ids()
    v, ctx = rf.load_view("v1")
    sup, an = rf.sup, rf.an
    folds = np.array(ctx["folds"])
    idx = [i for i, r in enumerate(v) if r["ending"] in an.CONTESTED]
    con = [v[i] for i in idx]
    fcon = folds[idx]
    pos = {r["case_id"]: k for k, r in enumerate(con)}
    ct_oof = sup.case_type_oof(con, fcon, category_source="pre_decision")
    yd = np.array([bool(con[pos[i]]["y"]) for i in ids])
    courts_d = [con[pos[i]]["court"] for i in ids]
    ctb_d = np.array([bool(ct_oof[i]["claimant_prevailed_ai"]) for i in ids])
    old = d6.load_probs()
    p_old = np.array([old[i]["claimant_win_probability"] for i in ids])
    bt = Boot(courts_d, reps=REPS)
    mct = bt.mcc(yd, ctb_d)
    zd, cd = load_arm("z_dev"), load_arm("c_dev")
    dev = {"n": len(ids), "case_type_mcc": mcc1(yd, ctb_d), "old_prompt_mcc_at_registered": mcc1(yd, p_old > thr_old)}
    if len(cd) == len(ids):
        p_c = np.array([cd[i]["claimant_win_probability"] for i in ids])
        thr_c, best_c = tune(yd, p_c)
        for nm, thr in (("at_registered_0.75", thr_old), ("at_own_tuned", thr_c)):
            pr = p_c > thr
            b1 = bt.mcc(yd, pr)
            dev["arm_c_" + nm] = {"threshold": thr, "mcc": mcc1(yd, pr), "minus_case_type": diff_stats(b1 - mct, mcc1(yd, pr) - mcc1(yd, ctb_d)),
                                  "minus_old_prompt": {"diff": mcc1(yd, pr) - mcc1(yd, p_old > thr_old), "ci95": ci(b1 - bt.mcc(yd, p_old > thr_old))}}
    else:
        dev["arm_c"] = f"incomplete ({len(cd)} of {len(ids)})"
    if len(zd) == len(ids):
        p_z = np.array([zd[i]["claimant_win_probability"] for i in ids])
        thr_z, best_z = tune(yd, p_z)
        dev["arm_z_threshold"] = thr_z
        dev["arm_z_dev_mcc_at_tuned"] = best_z
    else:
        thr_z = None
        dev["arm_z"] = f"incomplete ({len(zd)} of {len(ids)})"
    res["dev"] = dev
    # ---- held-out
    zh = load_arm("z_ho")
    if thr_z is not None and len(zh) == 1966:
        ck = {"H1": dd.Checkpoint(h2.OUT1 / "chh2_checkpoint.jsonl"), "H2": dd.Checkpoint(h2.OUT2 / "chh2_checkpoint.jsonl")}
        R = []
        for tag, rr, pc_ in (("H1", rows1, pcat1), ("H2", rows2, pcat2)):
            for d in rr:
                z_old = ck[tag].get("C", d["case_id"])
                cat = str(pc_[d["case_id"]])
                X = enc.transform(np.array([[cat]]))
                R.append({"set": tag, "y": bool(d["y"]), "court": d["complex"], "cat": cat, "old": float(z_old["claimant_win_probability"]), "new": float(zh[d["case_id"]]["claimant_win_probability"]),
                          "ctb": bool(ctm.predict(X)[0]), "ct": float(ctm.predict_proba(X)[:, 1][0])})

        def block(rows):
            y = np.array([r["y"] for r in rows]); courts = [r["court"] for r in rows]
            ctb = np.array([r["ctb"] for r in rows]); old_b = np.array([r["old"] > thr_old for r in rows]); new_b = np.array([r["new"] > thr_z for r in rows])
            bt2 = Boot(courts, reps=REPS)
            m0, m1, mc = bt2.mcc(y, old_b), bt2.mcc(y, new_b), bt2.mcc(y, ctb)
            au = lambda v_: float(d6.auc_weighted(y, v_, np.ones(len(y))))  # noqa: E731
            o = {"n": len(rows), "clusters": len(set(courts)), "mcc_arm_z": mcc1(y, new_b), "mcc_old_prompt": mcc1(y, old_b), "mcc_case_type": mcc1(y, ctb),
                 "z_minus_case_type": diff_stats(m1 - mc, mcc1(y, new_b) - mcc1(y, ctb)), "z_minus_old_prompt": {"diff": mcc1(y, new_b) - mcc1(y, old_b), "ci95": ci(m1 - m0)},
                 "agreement_z_with_case_type": float(np.mean(new_b == ctb)), "agreement_old_with_case_type": float(np.mean(old_b == ctb)),
                 "predicted_claimant_share": {"z": float(new_b.mean()), "old": float(old_b.mean()), "case_type": float(ctb.mean())},
                 "auroc": {"z": au(np.array([r["new"] for r in rows])), "old": au(np.array([r["old"] for r in rows])), "case_type": au(np.array([r["ct"] for r in rows]))}}
            return o
        res["held_out"] = {"threshold_z": thr_z, "H1+H2": block(R), "H1": block([r for r in R if r["set"] == "H1"]), "H2": block([r for r in R if r["set"] == "H2"]), "H1+H2 non-debt": block([r for r in R if r["cat"] != DEBT])}
        d_ = res["held_out"]["H1+H2"]["z_minus_case_type"]
        res["reading_z"] = {"upper_one_sided_95": d_["upper_one_sided_95"], "lower_95": d_["ci95"][0],
                            "null_not_built_in (upper < +0.05)": bool(d_["upper_one_sided_95"] < 0.05), "null_was_artefact_of_line (lower > 0)": bool(d_["ci95"][0] > 0)}
    else:
        res["held_out"] = f"incomplete ({len(zh)} of 1966) or no dev threshold"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "r18_analysis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    f3 = lambda x: f"{x:+.3f}"  # noqa: E731
    L = ["# R18: no-line prompt (arm Z) and clean-category dev rerun (arm C) (entry R18; sarvam-105b)", ""]
    d = res["dev"]
    L.append(f"Dev fully contested rows {d['n']}: case type MCC {f3(d['case_type_mcc'])}; old dev frozen prompt (outcome-aware category line) at {thr_old:.2f}: {f3(d['old_prompt_mcc_at_registered'])}.")
    for k in ("arm_c_at_registered_0.75", "arm_c_at_own_tuned"):
        if k in d:
            e = d[k]; m = e["minus_case_type"]; o = e["minus_old_prompt"]
            L.append(f"* Arm C {k.replace('arm_c_', '')} (threshold {e['threshold']:.2f}): MCC {f3(e['mcc'])}; minus case type {f3(m['diff'])} ({f3(m['ci95'][0])} to {f3(m['ci95'][1])}); minus old dev prompt {f3(o['diff'])} ({f3(o['ci95'][0])} to {f3(o['ci95'][1])}).")
    if "arm_c" in d:
        L.append(f"* Arm C: {d['arm_c']}")
    if "arm_z_threshold" in d:
        L.append(f"* Arm Z dev: tuned threshold {d['arm_z_threshold']:.2f} (dev MCC {f3(d['arm_z_dev_mcc_at_tuned'])}).")
    if isinstance(res["held_out"], dict):
        L += ["", "## Held-out (arm Z at its dev-tuned threshold)", ""]
        for k in ("H1+H2", "H1", "H2", "H1+H2 non-debt"):
            e = res["held_out"][k]; m = e["z_minus_case_type"]; o = e["z_minus_old_prompt"]
            L.append(f"* {k} (n {e['n']}): MCC Z {f3(e['mcc_arm_z'])}, old prompt {f3(e['mcc_old_prompt'])}, case type {f3(e['mcc_case_type'])}; Z minus case type {f3(m['diff'])} ({f3(m['ci95'][0])} to {f3(m['ci95'][1])}, upper {f3(m['upper_one_sided_95'])}); Z minus old {f3(o['diff'])} ({f3(o['ci95'][0])} to {f3(o['ci95'][1])}); agreement with case type: Z {100 * e['agreement_z_with_case_type']:.1f}%, old {100 * e['agreement_old_with_case_type']:.1f}%; AUROC Z {e['auroc']['z']:.3f}, old {e['auroc']['old']:.3f}, case type {e['auroc']['case_type']:.3f}.")
        r = res["reading_z"]
        L += ["", f"**Registered reading rule (Z, pooled):** upper limit {f3(r['upper_one_sided_95'])}, lower limit {f3(r['lower_95'])} -> null not built in by the line: {r['null_not_built_in (upper < +0.05)']}; null an artefact of the line: {r['null_was_artefact_of_line (lower > 0)']}."]
    else:
        L += ["", f"Held-out: {res['held_out']}"]
    (h2.ROOT / "docs" / "paper" / "R18_RESULT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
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
