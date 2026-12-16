"""H2 (docs/paper/PREREGISTRATION.md, entry 'H2'): the four-shot run on the H2 non-debt fully contested rows and the H2 analyses. DEV examples only; no test id; no H1 re-scoring (H1 predictions are read from their stored checkpoints).

  python -X utf8 -m scripts.h2_run_score fourshot [--workers 8]     (Sarvam; resumable; only non-debt fully contested H2 rows with an extract)
  python -X utf8 -m scripts.h2_run_score analyse                    (CPU only)
Output: data_cache/paper1/heldout_apts2/fewshot_checkpoint.jsonl; data_cache/paper1/review_fixes/h2_analysis.json; docs/paper/H2_ANALYSIS.md
Run the tag and frozen-prompt steps first: python -m scripts.heldout_apts_score tag heldout_apts2 'H2 ...' ; python -m scripts.heldout_apts_score chh2 heldout_apts2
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
import scripts.fewshot_run as fr  # noqa: E402
import scripts.paper1_district_dev as dd  # noqa: E402
import scripts.paper1_second_run as sr  # noqa: E402

DATA = fr.DATA
DIR2, DIR1 = "heldout_apts2", "heldout_apts"
OUT2, OUT1 = DATA / "paper1" / DIR2, DATA / "paper1" / DIR1
CK2 = OUT2 / "fewshot_checkpoint.jsonl"
ROOT = fr.ROOT
DEBT = "small_claims_debt_recovery"
REPS = 10000


def rows_for(dirname: str, nondebt_only: bool):
    import scripts.heldout_apts_score as hs

    out = DATA / "paper1" / dirname
    L = {d["case_id"]: d for d in json.loads((out / "case_layers.json").read_text(encoding="utf-8"))}
    newx = hs.load_new_extracts(dirname)
    pcat = hs.predicted_categories(newx)
    rows = sorted([d for d in L.values() if d.get("v1") in hs.CONTESTED and d.get("doc_type") == "judgment" and d.get("kept") and d.get("y") is not None and d["case_id"] in newx
                   and (not nondebt_only or pcat.get(d["case_id"]) not in (None, DEBT))], key=lambda d: hashlib.sha256(f"{fr.SEED}:order:{d['case_id']}".encode()).hexdigest())
    return hs, L, newx, pcat, rows


def cmd_fourshot(a) -> int:
    from scripts import eval_models

    os.environ["DIGINYAYA_LLM_PROVIDER"] = "sarvam"
    eval_models.pin(use_llm=True)
    from app import llm

    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_h2_fewshot.db")
    sr.setup_retrieval()
    from app import db

    db.init_db()
    os.environ["DIGINYAYA_USE_LLM"] = "1"
    _run_dev, ext_dev, _fold, pool, _byid = fr.setup()
    hs, L, newx, pcat, rows = rows_for(DIR2, True)
    print(json.dumps({"h2_non_debt_fully_contested_with_extract": len(rows)}), flush=True)
    est = len(rows) * 0.09
    if est > 90:
        print(f"STOP: estimated Rs {est:.0f} exceeds the Rs 90 guard for this step", flush=True)
        return 3
    ext = dict(ext_dev)
    cases = []
    for d in rows:
        ext[d["case_id"]] = {"case_id": d["case_id"], "text": newx[d["case_id"]], "method": "rule"}
        cases.append({"case_id": d["case_id"], "category": pcat[d["case_id"]], "source": {"court": d["complex"], "disposal": d["v1"]}, "case_description": newx[d["case_id"]] or "", "state": "Andhra Pradesh / Telangana held-out 2"})
    allpool = {lab: sorted(i for ids in pool[lab].values() for i in ids) for lab in (True, False)}
    system = sr.system_prompt(True)

    def one(c):
        import time

        rng = random.Random(int(hashlib.sha256(f"{fr.SEED}:{c['case_id']}".encode()).hexdigest()[:12], 16))
        demos = [(i, lab) for lab in (True, False) for i in rng.sample(allpool[lab], fr.K_SHOT // 2)]
        rng.shuffle(demos)
        prompt = fr.build(c, ext, demos)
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

    ck = dd.Checkpoint(CK2)
    usage = dd.run_system(fr.SYSTEM, cases, one, ck, a.workers, llm, log_every=50, retry_rounds=3)
    print(json.dumps({"spent_inr_excl_gst": usage.get("cost_inr_excl_gst")}), flush=True)
    return 0


def cmd_analyse(_a) -> int:
    import scripts.paper1_d6 as d6
    import scripts.paper1_review_fixes as rf
    from scripts.paper1_bundle_posthoc import Boot, ci, mcc1
    from scripts.paper_v3_analyses import diff_stats
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    hs, L2, newx2, pcat2, rows2 = rows_for(DIR2, False)
    _hs, L1, newx1, pcat1, rows1 = rows_for(DIR1, False)
    enc, ctm, thr, _ = hs.dev_fits()
    ck1z = dd.Checkpoint(OUT1 / "chh2_checkpoint.jsonl")
    ck2z = dd.Checkpoint(OUT2 / "chh2_checkpoint.jsonl")
    ck1f = dd.Checkpoint(OUT1 / "fewshot_h1_checkpoint.jsonl")
    ck2f = dd.Checkpoint(CK2)
    # dev TF-IDF on extracts (R16 settings), fitted on dev contested rows with an extract
    sup, an = rf.sup, rf.an
    v, _ctx = rf.load_view("v1")
    con = [r for r in v if r["ending"] in an.CONTESTED]
    ext = sup.v2_extract_map()
    have = [r for r in con if ext.get(r["case_id"])]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True, stop_words="english")
    lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", solver="liblinear").fit(vec.fit_transform([ext[r["case_id"]] for r in have]), np.array([bool(r["y"]) for r in have]))
    ps = hs.DATA / "paper1" / "heldout_apts" / "dev_categoriser.pkl"  # noqa: F841 (categoriser is loaded inside hs.predicted_categories)

    def pack(rows, newx, pcat, ckz, ckf, tag):
        out = []
        for d in rows:
            z = ckz.get("C", d["case_id"])
            if not (isinstance(z, dict) and z.get("claimant_win_probability") is not None):
                continue
            f = ckf.get(fr.SYSTEM, d["case_id"])
            out.append({"id": d["case_id"], "y": bool(d["y"]), "court": d["complex"], "cat": pcat[d["case_id"]], "z": float(z["claimant_win_probability"]), "f": float(f["claimant_win_probability"]) if isinstance(f, dict) else np.nan, "set": tag})
        return out

    R2, R1 = pack(rows2, newx2, pcat2, ck2z, ck2f, "H2"), pack(rows1, newx1, pcat1, ck1z, ck1f, "H1")
    # A3 (30 Nov 2026): pack() skips a row that has no parsed Sarvam answer; every paired comparison below needs the same rows for every method, so fail loudly if any row was dropped
    from scripts.row_set_guard import assert_same_rows

    assert_same_rows({"rows with a v2 extract": [d["case_id"] for d in rows2], "rows packed (parsed answer)": [r["id"] for r in R2]}, context="H2 analyse")
    assert_same_rows({"rows with a v2 extract": [d["case_id"] for d in rows1], "rows packed (parsed answer)": [r["id"] for r in R1]}, context="H1 analyse")
    allx = {**newx1, **newx2}
    for r in R1 + R2:
        r["ct"] = float(ctm.predict_proba(enc.transform(np.array([[str(r["cat"])]])))[:, 1][0])
        r["ctb"] = bool(ctm.predict(enc.transform(np.array([[str(r["cat"])]])))[0])
        r["tf"] = float(lr.predict_proba(vec.transform([allx[r["id"]]]))[:, 1][0])

    def mcc_block(R, label):
        y = np.array([r["y"] for r in R]); courts = [r["court"] for r in R]
        pred = np.array([r["z"] > thr for r in R]); base = np.array([r["ctb"] for r in R])
        bt = Boot(courts, reps=REPS)
        b1, b0 = bt.mcc(y, pred), bt.mcc(y, base)
        return {"n": len(R), "clusters": len(set(courts)), "claimant_rate": float(y.mean()), "mcc": mcc1(y, pred), "mcc_ci95": ci(b1), "case_type_mcc": mcc1(y, base), **diff_stats(b1 - b0, mcc1(y, pred) - mcc1(y, base))}

    def auroc_block(R, keys):
        y = np.array([r["y"] for r in R]); courts = [r["court"] for r in R]
        sc = {k: np.array([r[k] for r in R]) for k in keys}
        ok = np.ones(len(R), bool)
        for s in sc.values():
            ok &= ~np.isnan(s)
        y2, c2 = y[ok], [c for c, o in zip(courts, ok) if o]
        bs = {k: d6.boot_auc(y2, s[ok], c2, reps=REPS) for k, s in sc.items()}
        aur = lambda s: float(d6.auc_weighted(y2, s, np.ones(len(y2))))  # noqa: E731
        res = {"n": int(ok.sum()), "clusters": len(set(c2)), "auroc": {k: {"auroc": aur(s[ok]), "ci95": ci(bs[k])} for k, s in sc.items()}, "minus": {}}
        for k in keys:
            if k in ("ct", "tf"):
                continue
            res["minus"][k] = {m: {"diff": aur(sc[k][ok]) - aur(sc[m][ok]), "ci95": ci(bs[k] - bs[m])} for m in keys if m != k and m in ("ct", "tf")}
        return res

    res = {"threshold": thr, "H2": {}, "H1_plus_H2": {}}
    nd2 = [r for r in R2 if r["cat"] != DEBT]
    nd1 = [r for r in R1 if r["cat"] != DEBT]
    res["H2"]["fully_contested_mcc"] = mcc_block(R2, "H2 FC")
    res["H2"]["non_debt_mcc"] = mcc_block(nd2, "H2 nd") if len(nd2) >= 30 else {"not_scored": len(nd2)}
    res["H2"]["fully_contested_auroc"] = auroc_block(R2, ["z", "ct", "tf"])
    if len(nd2) >= 30:
        res["H2"]["non_debt_auroc"] = auroc_block(nd2, ["z", "f", "ct", "tf"])
        res["H2"]["non_debt_fourshot_mcc"] = None
        sub = [r for r in nd2 if not np.isnan(r["f"])]
        y = np.array([r["y"] for r in sub]); courts = [r["court"] for r in sub]
        thr_f = json.loads((ROOT / "backend" / "data_cache" / "paper1" / "review_fixes" / "fewshot_h1.json").read_text(encoding="utf-8"))["dev_threshold"]
        pred = np.array([r["f"] > thr_f for r in sub]); base = np.array([r["ctb"] for r in sub])
        bt = Boot(courts, reps=REPS)
        b1, b0 = bt.mcc(y, pred), bt.mcc(y, base)
        res["H2"]["non_debt_fourshot_mcc"] = {"n": len(sub), "mcc": mcc1(y, pred), "mcc_ci95": ci(b1), "case_type_mcc": mcc1(y, base), **diff_stats(b1 - b0, mcc1(y, pred) - mcc1(y, base)), "threshold": thr_f}
    both = R1 + R2
    ndb = nd1 + nd2
    res["H1_plus_H2"]["fully_contested_mcc"] = mcc_block(both, "FC")
    res["H1_plus_H2"]["non_debt_mcc"] = mcc_block(ndb, "ND")
    res["H1_plus_H2"]["non_debt_auroc"] = auroc_block(ndb, ["z", "f", "ct", "tf"])
    res["category_counts_H2"] = {c: sum(1 for r in R2 if r["cat"] == c) for c in sorted({r["cat"] for r in R2})}
    # registered reading rules
    na = res["H2"].get("non_debt_auroc")
    if na:
        fm = na["minus"]["f"]
        res["reading"] = {"lead_confirmed": bool(fm["tf"]["ci95"][0] > 0 and fm["ct"]["ci95"][0] > 0), "four_shot_minus_tfidf": fm["tf"], "four_shot_minus_case_type": fm["ct"]}
    res["reading_main_null_replicated"] = bool(res["H2"]["fully_contested_mcc"]["upper_one_sided_95"] < 0.05)
    (rf.OUT / "h2_analysis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    f3 = lambda x: f"{x:+.3f}"  # noqa: E731
    L = ["# H2: second held-out AP/Telangana set (non-debt enlarged); analyses per the registration entry H2", "", f"Frozen-prompt threshold (dev) {thr:.2f}. H2 fully contested answered rows {res['H2']['fully_contested_mcc']['n']} ({res['H2']['fully_contested_mcc']['clusters']} courts); category counts {res['category_counts_H2']}.", ""]
    for part, d in (("H2 fully contested: frozen prompt minus case type (MCC)", res["H2"]["fully_contested_mcc"]), ("H2 non-debt: frozen prompt minus case type (MCC)", res["H2"]["non_debt_mcc"]), ("H1+H2 fully contested (MCC)", res["H1_plus_H2"]["fully_contested_mcc"]), ("H1+H2 non-debt (MCC)", res["H1_plus_H2"]["non_debt_mcc"])):
        if "not_scored" in d:
            L.append(f"**{part}:** not scored ({d['not_scored']} rows)."); continue
        L.append(f"**{part}** (n {d['n']}, {d['clusters']} courts, claimant rate {100 * d['claimant_rate']:.1f}%): MCC {f3(d['mcc'])}, case type {f3(d['case_type_mcc'])}, difference {f3(d['diff'])} ({f3(d['ci95'][0])} to {f3(d['ci95'][1])}), one-sided 95% upper {f3(d['upper_one_sided_95'])}, p {d['p_two_sided']:.4f}, TOST p at 0.05 / 0.07 {d['tost']['0.05']['p']:.3f} / {d['tost']['0.07']['p']:.3f}.")
    if "non_debt_fourshot_mcc" in res["H2"] and res["H2"]["non_debt_fourshot_mcc"]:
        d = res["H2"]["non_debt_fourshot_mcc"]
        L.append(f"**H2 non-debt four-shot minus case type (MCC, dev threshold {d['threshold']:.2f})** (n {d['n']}): MCC {f3(d['mcc'])}, case type {f3(d['case_type_mcc'])}, difference {f3(d['diff'])} ({f3(d['ci95'][0])} to {f3(d['ci95'][1])}), p {d['p_two_sided']:.4f}.")
    for part, d in (("H2 fully contested AUROC", res["H2"]["fully_contested_auroc"]), ("H2 non-debt AUROC", res["H2"].get("non_debt_auroc")), ("H1+H2 non-debt AUROC", res["H1_plus_H2"]["non_debt_auroc"])):
        if not d:
            continue
        L.append(f"**{part}** (n {d['n']}, {d['clusters']} courts): " + "; ".join(f"{k} {v['auroc']:.3f} ({v['ci95'][0]:.3f} to {v['ci95'][1]:.3f})" for k, v in d["auroc"].items()) + ". Differences: " + "; ".join(f"{k} minus {m} {f3(x['diff'])} ({f3(x['ci95'][0])} to {f3(x['ci95'][1])})" for k, dm in d["minus"].items() for m, x in dm.items()) + ".")
    L.append("")
    L.append(f"**Reading rules (registered):** main null replicated (upper limit below +0.05): {res['reading_main_null_replicated']}; non-debt AUROC lead confirmed: {res.get('reading', {}).get('lead_confirmed')}.")
    (ROOT / "docs" / "paper" / "H2_ANALYSIS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fourshot")
    f.add_argument("--workers", type=int, default=8)
    sub.add_parser("analyse")
    a = ap.parse_args()
    return cmd_fourshot(a) if a.cmd == "fourshot" else cmd_analyse(a)


if __name__ == "__main__":
    raise SystemExit(main())
