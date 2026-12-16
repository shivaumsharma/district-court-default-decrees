"""R13 (docs/paper/PREREGISTRATION.md, 27 Nov 2026): four-shot condition of the frozen C+H2 instruction on the 1,861 dev fully contested rows. DEV ONLY; sarvam-105b; no test id (asserted).

  python -X utf8 -m scripts.fewshot_run run [--smoke N] [--workers 5] [--cap-inr 150]     (from backend/; resumable; Sarvam)
  python -X utf8 -m scripts.fewshot_run score                                                (CPU only)

Examples: the first 1,500 characters of the pre-decision extract of four OTHER dev fully contested cases in OTHER court folds than the query (two claimant wins, two respondent wins), chosen by a seeded hash of the query id.
The CASE TYPE and REFERENCE lines of the zero-shot prompt are dropped (outcome-aware category, see the registration). Output: data_cache/paper1/e3/fewshot_checkpoint.jsonl; scoring: data_cache/paper1/review_fixes/fewshot.json, docs/paper/FEWSHOT.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import scripts.paper1_bundle as pb  # noqa: E402
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper1_district_dev as dd  # noqa: E402
import scripts.paper1_second_run as sr  # noqa: E402

DATA = d6.DATA
E3 = DATA / "paper1" / "e3"
CK = E3 / "fewshot_checkpoint.jsonl"
IDS = E3 / "ids_fc.json"
ROOT = Path(__file__).resolve().parents[2]
SEED, K_SHOT, DEMO_CHARS, SYSTEM = 20261127, 4, 1500, "FS"


def build(case: dict, ext: dict, demos: list[tuple[str, bool]]) -> str:
    xc = sr.x_case(case, ext[case["case_id"]])
    text, amount = xc["case_description"], xc["_x_amount"]
    ex = "".join(f"EXAMPLE {i + 1} (a decided case of the same kind; first part of the record):\n{ext[cid]['text'][:DEMO_CHARS].strip()}\nOUTCOME: {'claimant prevailed' if won else 'respondent prevailed'}\n\n" for i, (cid, won) in enumerate(demos))
    return ("You are deciding an Indian civil suit (first instance, district court) from the case record below. Decide who prevails. "
            f"Return JSON only: {pb.SPEC}. "
            '"claimant_prevails" is true if the court should rule for the claimant (whoever brought the claim), and false if it should rule for the respondent.\n\n'
            f"Here are {len(demos)} decided cases of the same kind, with their outcomes, for calibration:\n\n{ex}"
            f"NOW DECIDE THIS CASE.\nCASE RECORD:\n{text}\n\nCLAIM AMOUNT: Rs. {amount:,.0f}")


def setup():
    cases_all = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    man = json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))
    assert not ({c["case_id"] for c in cases_all} & set(man["test_ids"])), "a test case is in the loaded set"
    ids = json.loads(IDS.read_text(encoding="utf-8"))
    assert len(ids) == 1861 and not (set(ids) & set(man["test_ids"]))
    run, ext, _pri = pb.load_subset_cases(str(IDS))
    run = [c for c in run if (ext.get(c["case_id"]) or {}).get("text")]
    fold = pb.folds_by_court(cases_all)
    byid = {c["case_id"]: c for c in cases_all}
    pool = {True: {}, False: {}}
    for i in ids:
        c = byid.get(i)
        lab = pb.contested_label(c) if c else None
        if lab is None or not (ext.get(i) or {}).get("text"):
            continue
        pool[lab].setdefault(fold[pb.court_of(c)], []).append(i)
    return run, ext, fold, pool, byid


def demos_for(cid: str, case: dict, fold: dict, pool: dict) -> list[tuple[str, bool]]:
    f = fold[pb.court_of(case)]
    rng = random.Random(int(hashlib.sha256(f"{SEED}:{cid}".encode()).hexdigest()[:12], 16))
    got = []
    for lab in (True, False):
        cands = sorted(i for ff, ids in pool[lab].items() if ff != f for i in ids)
        got += [(i, lab) for i in rng.sample(cands, K_SHOT // 2)]
    rng.shuffle(got)
    return got


def cmd_run(a) -> int:
    from scripts import eval_models

    os.environ["DIGINYAYA_LLM_PROVIDER"] = "sarvam"
    stamp = eval_models.pin(use_llm=True)
    from app import llm

    print(f"models: {stamp}", flush=True)
    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_fewshot.db")
    sr.setup_retrieval()
    from app import db

    db.init_db()
    os.environ["DIGINYAYA_USE_LLM"] = "1"
    run, ext, fold, pool, byid = setup()
    run = sorted(run, key=lambda c: hashlib.sha256(f"{SEED}:order:{c['case_id']}".encode()).hexdigest())     # execution order only (a hash order, so any prefix is a random sample); prompts do not depend on it
    if a.smoke:
        run = run[: a.smoke]
    ck = dd.Checkpoint(CK)
    system = sr.system_prompt(True)

    def one(c):
        import time

        prompt = build(c, ext, demos_for(c["case_id"], byid[c["case_id"]], fold, pool))
        for att in range(3):
            got = llm.generate_json(prompt, system=system, max_tokens=2000, temperature=0.0, model=eval_models.pipeline_model())
            try:
                pr = float(got.get("claimant_win_probability")) if isinstance(got, dict) else None
            except (TypeError, ValueError):
                pr = None
            if isinstance(got, dict) and isinstance(got.get("claimant_prevails"), bool) and pr is not None and 0.0 <= pr <= 1.0:
                return {"claimant_prevailed_ai": got["claimant_prevails"], "claimant_win_probability": pr, "reason": got.get("reason")}
            time.sleep(35)
        return None

    spent, chunk = 0.0, 200
    for s in range(0, len(run), chunk):
        part = run[s:s + chunk]
        usage = dd.run_system(SYSTEM, part, one, ck, a.workers, llm, log_every=50, retry_rounds=3)
        spent += float(usage.get("cost_inr_excl_gst") or 0.0)
        print(json.dumps({"done_through": s + len(part), "of": len(run), "spent_inr_excl_gst": round(spent, 2)}), flush=True)
        if spent >= a.cap_inr:
            print(f"STOP: cost guard Rs {a.cap_inr} reached", flush=True)
            return 4
    return 0


def cmd_score(_a) -> int:
    import scripts.paper1_review_fixes as rf
    from scripts import canonical as C
    from scripts.paper1_bundle_posthoc import Boot, ci, mcc1
    from scripts.paper1_stress import _b, h2
    from scripts.paper_v3_analyses import diff_stats, holm  # noqa: F401

    sup, an, OUT = rf.sup, rf.an, rf.OUT
    v, ctx = rf.load_view("v1")
    folds = np.array(ctx["folds"])
    idx = [i for i, r in enumerate(v) if r["ending"] in an.CONTESTED]
    con = [v[i] for i in idx]
    fcon = folds[idx]
    ids = [r["case_id"] for r in con]
    y_all = {r["case_id"]: bool(r["y"]) for r in con}
    court_all = {r["case_id"]: r["court"] for r in con}
    ct_all = sup.case_type_oof(con, fcon, category_source="pre_decision")
    pc = sup.pre_decision_categories(con, fcon)
    cases = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    rr = pb.folds_by_court(cases)
    court_pb = {c["case_id"]: pb.court_of(c) for c in cases}
    fc_ids = json.loads(IDS.read_text(encoding="utf-8"))
    ck = dd.Checkpoint(CK)
    ok = [i for i in fc_ids if i in y_all and isinstance(ck.get(SYSTEM, i), dict) and ck.get(SYSTEM, i).get("claimant_win_probability") is not None]
    y = np.array([y_all[i] for i in ok])
    p = np.array([ck.get(SYSTEM, i)["claimant_win_probability"] for i in ok])
    bfold = np.array([rr[court_pb[i]] for i in ok])
    C.check_folds([court_pb[i] for i in ok], list(bfold))
    pred, _ = h2(p, y, bfold)
    base = np.array([_b(ct_all[i]) for i in ok])
    courts = [court_all[i] for i in ok]
    res = {"rows_requested": len(fc_ids), "rows_answered": len(ok), "failed": len(fc_ids) - len(ok), "claimant_rate": float(y.mean()), "accuracy": float((pred == y).mean()), "always_claimant_accuracy": float(y.mean()), "predicted_claimant_share": float(pred.mean())}

    def block(mask):
        bt = Boot([c for c, m in zip(courts, mask) if m], reps=10000)
        yy, pp, bb = y[mask], pred[mask], base[mask]
        b1, b0 = bt.mcc(yy, pp), bt.mcc(yy, bb)
        return {"n": int(mask.sum()), "mcc": mcc1(yy, pp), "mcc_ci95": ci(b1), "case_type_mcc": mcc1(yy, bb), **diff_stats(b1 - b0, mcc1(yy, pp) - mcc1(yy, bb))}

    allm = np.ones(len(ok), bool)
    res["all"] = block(allm)
    nd = np.array([pc[i] != "small_claims_debt_recovery" for i in ok])
    res["non_debt"] = block(nd) if nd.sum() >= 30 else {"not_scored": int(nd.sum())}
    from sklearn.metrics import roc_auc_score

    res["auroc"] = float(roc_auc_score(y, p))
    (OUT / "fewshot.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    a_, n_ = res["all"], res["non_debt"]
    L = ["# R13: four-shot C+H2 instruction, dev fully contested rows (sarvam-105b)", "", f"Rows answered {res['rows_answered']:,} of {res['rows_requested']:,} ({res['failed']} without a parsed answer). Claimant rate {100 * res['claimant_rate']:.1f}%; accuracy {100 * res['accuracy']:.1f}% (always-claimant {100 * res['always_claimant_accuracy']:.1f}%); predicted-claimant share {100 * res['predicted_claimant_share']:.1f}%; AUROC {res['auroc']:.3f}.", "",
         f"**All rows:** MCC {a_['mcc']:+.3f} ({a_['mcc_ci95'][0]:+.3f} to {a_['mcc_ci95'][1]:+.3f}); case type (CT1) {a_['case_type_mcc']:+.3f}; difference {a_['diff']:+.3f} ({a_['ci95'][0]:+.3f} to {a_['ci95'][1]:+.3f}); one-sided 95% upper {a_['upper_one_sided_95']:+.3f}; p {a_['p_two_sided']:.4f}; TOST p at 0.05 / 0.07 {a_['tost']['0.05']['p']:.3f} / {a_['tost']['0.07']['p']:.3f}."]
    if "not_scored" not in n_:
        L.append(f"**Non-debt rows (n={n_['n']}):** MCC {n_['mcc']:+.3f} ({n_['mcc_ci95'][0]:+.3f} to {n_['mcc_ci95'][1]:+.3f}); case type {n_['case_type_mcc']:+.3f}; difference {n_['diff']:+.3f} ({n_['ci95'][0]:+.3f} to {n_['ci95'][1]:+.3f}); p {n_['p_two_sided']:.4f}.")
    (ROOT / "docs" / "paper" / "FEWSHOT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


CK_H1 = DATA / "paper1" / "heldout_apts" / "fewshot_h1_checkpoint.jsonl"


def _h1_rows():
    import scripts.heldout_apts_score as hs

    out = DATA / "paper1" / "heldout_apts"
    L = {d["case_id"]: d for d in json.loads((out / "case_layers.json").read_text(encoding="utf-8"))}
    newx = hs.load_new_extracts("heldout_apts")
    pcat = hs.predicted_categories(newx)
    rows = sorted([d for d in L.values() if d.get("v1") in hs.CONTESTED and d.get("doc_type") == "judgment" and d.get("kept") and d.get("y") is not None and d["case_id"] in newx and pcat.get(d["case_id"]) not in (None, "small_claims_debt_recovery")],
                  key=lambda d: hashlib.sha256(f"{SEED}:order:{d['case_id']}".encode()).hexdigest())
    return hs, L, newx, pcat, rows


def cmd_h1run(a) -> int:
    from scripts import eval_models

    os.environ["DIGINYAYA_LLM_PROVIDER"] = "sarvam"
    eval_models.pin(use_llm=True)
    from app import llm

    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_fewshot_h1.db")
    sr.setup_retrieval()
    from app import db

    db.init_db()
    os.environ["DIGINYAYA_USE_LLM"] = "1"
    run_dev, ext_dev, _fold, pool, _byid = setup()
    hs, L, newx, pcat, rows = _h1_rows()
    print(json.dumps({"h1_non_debt_fully_contested_with_extract": len(rows)}), flush=True)
    ext = dict(ext_dev)
    cases = []
    for d in rows:
        ext[d["case_id"]] = {"case_id": d["case_id"], "text": newx[d["case_id"]], "method": "rule"}
        cases.append({"case_id": d["case_id"], "category": pcat[d["case_id"]], "source": {"court": d["complex"], "disposal": d["v1"]}, "case_description": newx[d["case_id"]] or "", "state": "Andhra Pradesh / Telangana held-out"})
    allpool = {lab: sorted(i for ids in pool[lab].values() for i in ids) for lab in (True, False)}
    system = sr.system_prompt(True)

    def one(c):
        import time

        rng = random.Random(int(hashlib.sha256(f"{SEED}:{c['case_id']}".encode()).hexdigest()[:12], 16))
        demos = [(i, lab) for lab in (True, False) for i in rng.sample(allpool[lab], K_SHOT // 2)]
        rng.shuffle(demos)
        prompt = build(c, ext, demos)
        for _ in range(3):
            got = llm.generate_json(prompt, system=system, max_tokens=2000, temperature=0.0, model=eval_models.pipeline_model())
            try:
                pr = float(got.get("claimant_win_probability")) if isinstance(got, dict) else None
            except (TypeError, ValueError):
                pr = None
            if isinstance(got, dict) and isinstance(got.get("claimant_prevails"), bool) and pr is not None and 0.0 <= pr <= 1.0:
                return {"claimant_prevailed_ai": got["claimant_prevails"], "claimant_win_probability": pr, "reason": got.get("reason")}
            time.sleep(35)
        return None

    ck = dd.Checkpoint(CK_H1)
    usage = dd.run_system(SYSTEM, cases, one, ck, a.workers, llm, log_every=50, retry_rounds=3)
    print(json.dumps({"spent_inr_excl_gst": usage.get("cost_inr_excl_gst")}), flush=True)
    return 0


def cmd_h1score(_a) -> int:
    from scripts.paper1_bundle_posthoc import Boot, ci, mcc1
    from scripts.paper_v3_analyses import diff_stats

    hs, L, newx, pcat, rows = _h1_rows()
    # dev-wide threshold from the dev four-shot probabilities (fixed before the H1 run)
    import scripts.paper1_review_fixes as rf

    v, _ctx = rf.load_view("v1")
    ydev = {r["case_id"]: bool(r["y"]) for r in v if r["ending"] in rf.an.CONTESTED}
    ckd = dd.Checkpoint(CK)
    ids = [i for i in json.loads(IDS.read_text(encoding="utf-8")) if i in ydev and isinstance(ckd.get(SYSTEM, i), dict)]
    yy = np.array([ydev[i] for i in ids])
    pp = np.array([ckd.get(SYSTEM, i)["claimant_win_probability"] for i in ids])
    best, thr = -2.0, 0.5
    for t in np.arange(0.05, 0.951, 0.01):
        m = mcc1(yy, pp > t)
        if m > best + 1e-12:
            best, thr = m, float(t)
    enc, ct, _thr0, _ = hs.dev_fits()
    ck = dd.Checkpoint(CK_H1)
    ans = [d for d in rows if isinstance(ck.get(SYSTEM, d["case_id"]), dict) and ck.get(SYSTEM, d["case_id"]).get("claimant_win_probability") is not None]
    y = np.array([d["y"] for d in ans], bool)
    p = np.array([ck.get(SYSTEM, d["case_id"])["claimant_win_probability"] for d in ans])
    pred = p > thr
    base = ct.predict(enc.transform(np.array([[str(pcat[d["case_id"]])] for d in ans]))).astype(bool)
    bt = Boot([d["complex"] for d in ans], reps=10000)
    b1, b0 = bt.mcc(y, pred), bt.mcc(y, base)
    res = {"rows_requested": len(rows), "rows_answered": len(ans), "clusters": len({d["complex"] for d in ans}), "dev_threshold": thr, "dev_mcc_at_threshold": best, "claimant_rate": float(y.mean()), "predicted_claimant_share": float(pred.mean()),
           "mcc": mcc1(y, pred), "mcc_ci95": ci(b1), "case_type_mcc": mcc1(y, base), "case_type_ci95": ci(b0), **diff_stats(b1 - b0, mcc1(y, pred) - mcc1(y, base))}
    (ROOT / "backend" / "data_cache" / "paper1" / "review_fixes" / "fewshot_h1.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    L2 = ["# R14: four-shot prompt on the H1 non-debt fully contested rows (sarvam-105b; dev-wide threshold; one run)", "",
          f"Rows answered {res['rows_answered']} of {res['rows_requested']} ({res['clusters']} courts). Dev threshold {thr:.2f} (dev MCC at it {best:+.3f}). Claimant rate {100 * res['claimant_rate']:.1f}%; predicted-claimant share {100 * res['predicted_claimant_share']:.1f}%.", "",
          f"**MCC {res['mcc']:+.3f} ({res['mcc_ci95'][0]:+.3f} to {res['mcc_ci95'][1]:+.3f}); case type {res['case_type_mcc']:+.3f} ({res['case_type_ci95'][0]:+.3f} to {res['case_type_ci95'][1]:+.3f}); difference {res['diff']:+.3f} ({res['ci95'][0]:+.3f} to {res['ci95'][1]:+.3f}); p {res['p_two_sided']:.4f}; one-sided 95% upper {res['upper_one_sided_95']:+.3f}.**"]
    (ROOT / "docs" / "paper" / "FEWSHOT_H1.md").write_text("\n".join(L2) + "\n", encoding="utf-8")
    print("\n".join(L2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("h1run")
    h.add_argument("--workers", type=int, default=8)
    sub.add_parser("h1score")
    r = sub.add_parser("run")
    r.add_argument("--smoke", type=int, default=0)
    r.add_argument("--workers", type=int, default=5)
    r.add_argument("--cap-inr", type=float, default=150.0)
    sub.add_parser("score")
    a = ap.parse_args()
    return {"run": cmd_run, "score": cmd_score, "h1run": cmd_h1run, "h1score": cmd_h1score}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
