"""R17 analysis (docs/paper/PREREGISTRATION.md, 27 Nov 2026): InLegalBERT seeds and the LoRA fine-tuned LLM against case type. CPU only; reads stored outputs; no model call; no test id.

  python -X utf8 -m scripts.r17_analysis     (from backend/)    Output: data_cache/paper1/review_fixes/r17_analysis.json, docs/paper/R17_ANALYSIS.md
Parts that need files that do not exist yet are skipped and said so in the output.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper1_review_fixes as rf  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402
from scripts.paper_v3_analyses import diff_stats, holm  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[2]
SUP = rf.sup.OUT
LLM = rf.DATA / "paper1" / "llm_lora"
REPS = 10000
DEBT = "small_claims_debt_recovery"
GRID = np.arange(0.05, 0.951, 0.01)


def best_threshold(p, y, w=None):
    bt, bs = 0.5, -2.0
    for t in GRID:
        m = mcc1(y, p > t)
        if m > bs + 1e-12:
            bs, bt = m, float(t)
    return bt


def oof_threshold(p, y, folds):
    pred = np.zeros(len(p), bool)
    for k in sorted(set(folds)):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        pred[te] = p[te] > best_threshold(p[tr], y[tr])
    return pred


def main() -> int:
    sup, an = rf.sup, rf.an
    v, ctx = rf.load_view("v1")
    folds = np.array(ctx["folds"])
    idx = [i for i, r in enumerate(v) if r["ending"] in an.CONTESTED]
    con = [v[i] for i in idx]
    fcon = folds[idx]
    ids = [r["case_id"] for r in con]
    y = np.array([bool(r["y"]) for r in con])
    courts = np.array([r["court"] for r in con], dtype=object)
    fcj = json.loads((rf.OUT / "fully_contested.json").read_text(encoding="utf-8"))["cases"]
    K = np.array([bool(fcj[i]["kept"]) for i in ids])
    pc = sup.pre_decision_categories(con, fcon)
    ND = K & np.array([pc[i] != DEBT for i in ids])
    ct = np.array([bool(rf.sup.case_type_oof(con, fcon, category_source="pre_decision")[i]["claimant_prevailed_ai"]) for i in ids])
    cts = np.array(d6.casetype_scores(con, fcon, category_source="pre_decision"))
    res = {"seeds": {}, "llm": {}}
    L = ["# R17: extra InLegalBERT seeds and the LoRA fine-tuned LLM (dev fully contested rows unless stated)", ""]

    # ---- (a) InLegalBERT seeds
    for inp in ("description", "extract"):
        runs = {}
        f11 = SUP / f"inlegalbert_{inp}_v1_contested.json"
        d11 = json.loads(f11.read_text(encoding="utf-8"))["predictions"]
        runs[11] = {"bin": np.array([bool(d11[i]["claimant_prevailed_ai"] if isinstance(d11.get(i), dict) else d11.get(i)) for i in ids]), "prob": None}
        for s in (12, 13):
            f = SUP / f"inlegalbert_{inp}_v1_contested_seed{s}.json"
            if f.exists():
                pr = json.loads(f.read_text(encoding="utf-8"))["prob"]
                p = np.array([pr[i] for i in ids])
                runs[s] = {"bin": p > 0.5, "prob": p}
        bt = Boot(list(courts[K]), reps=REPS)
        b0 = bt.mcc(y[K], ct[K])
        out = {"per_seed": {}}
        for s, r in runs.items():
            b1 = bt.mcc(y[K], r["bin"][K])
            out["per_seed"][str(s)] = {"mcc": mcc1(y[K], r["bin"][K]), "diff_to_case_type": mcc1(y[K], r["bin"][K]) - mcc1(y[K], ct[K]), "diff_ci95": ci(b1 - b0)}
        if len(runs) >= 3:
            vote = sum(r["bin"].astype(int) for r in runs.values()) >= 2
            b1 = bt.mcc(y[K], vote[K])
            out["majority_vote"] = {"mcc": mcc1(y[K], vote[K]), **diff_stats(b1 - b0, mcc1(y[K], vote[K]) - mcc1(y[K], ct[K]))}
            ds = [x["diff_to_case_type"] for x in out["per_seed"].values()]
            out["seed_range_of_difference"] = [min(ds), max(ds)]
            out["mean_difference"] = float(np.mean(ds))
        probs = [r["prob"] for r in runs.values() if r["prob"] is not None]
        if probs and ND.sum() >= 30:
            mp = np.mean(probs, axis=0)
            bts = Boot  # noqa: F841
            a_nd = d6.boot_auc(y[ND], mp[ND], list(courts[ND]), reps=REPS)
            a_ct = d6.boot_auc(y[ND], cts[ND], list(courts[ND]), reps=REPS)
            out["non_debt_auroc_mean_prob"] = {"auroc_ci95": ci(a_nd), "auroc": float(d6.auc_weighted(y[ND], mp[ND], np.ones(int(ND.sum())))), "minus_case_type": float(d6.auc_weighted(y[ND], mp[ND], np.ones(int(ND.sum()))) - d6.auc_weighted(y[ND], cts[ND], np.ones(int(ND.sum())))),
                                               "ci95": ci(a_nd - a_ct), "n": int(ND.sum())}
        res["seeds"][inp] = out
        L.append(f"**InLegalBERT on {inp}s, fully contested (n {int(K.sum())}):** " + "; ".join(f"seed {s} MCC {x['mcc']:+.3f}, minus case type {x['diff_to_case_type']:+.3f} ({x['diff_ci95'][0]:+.3f} to {x['diff_ci95'][1]:+.3f})" for s, x in out["per_seed"].items()) + ".")
        if "majority_vote" in out:
            m = out["majority_vote"]
            L.append(f"  Three-seed majority vote MCC {m['mcc']:+.3f}, minus case type {m['diff']:+.3f} ({m['ci95'][0]:+.3f} to {m['ci95'][1]:+.3f}); per-seed differences range {out['seed_range_of_difference'][0]:+.3f} to {out['seed_range_of_difference'][1]:+.3f}, mean {out['mean_difference']:+.3f}.")
        if "non_debt_auroc_mean_prob" in out:
            a = out["non_debt_auroc_mean_prob"]
            L.append(f"  Non-debt rows (n {a['n']}): mean-probability AUROC {a['auroc']:.3f}, minus case type {a['minus_case_type']:+.3f} ({a['ci95'][0]:+.3f} to {a['ci95'][1]:+.3f}).")

    # ---- (b) LoRA fine-tuned LLM
    fo_ = LLM / "oof.json"
    if fo_.exists():
        o = json.loads(fo_.read_text(encoding="utf-8"))
        p = np.array([o["prob"][i] for i in ids])
        pred = oof_threshold(p, y, fcon)
        bt = Boot(list(courts[K]), reps=REPS)
        b1, b0 = bt.mcc(y[K], pred[K]), bt.mcc(y[K], ct[K])
        res["llm"]["dev_fully_contested"] = {"n": int(K.sum()), "mcc": mcc1(y[K], pred[K]), "case_type_mcc": mcc1(y[K], ct[K]), **diff_stats(b1 - b0, mcc1(y[K], pred[K]) - mcc1(y[K], ct[K])), "accuracy": float((pred[K] == y[K]).mean()), "predicted_claimant_share": float(pred[K].mean())}
        a1, a0 = d6.boot_auc(y[K], p[K], list(courts[K]), reps=REPS), d6.boot_auc(y[K], cts[K], list(courts[K]), reps=REPS)
        res["llm"]["dev_fc_auroc"] = {"auroc": float(d6.auc_weighted(y[K], p[K], np.ones(int(K.sum())))), "minus_case_type": float(d6.auc_weighted(y[K], p[K], np.ones(int(K.sum()))) - d6.auc_weighted(y[K], cts[K], np.ones(int(K.sum())))), "ci95": ci(a1 - a0)}
        if ND.sum() >= 30:
            bn = Boot(list(courts[ND]), reps=REPS)
            n1, n0 = bn.mcc(y[ND], pred[ND]), bn.mcc(y[ND], ct[ND])
            res["llm"]["dev_non_debt"] = {"n": int(ND.sum()), "mcc": mcc1(y[ND], pred[ND]), "case_type_mcc": mcc1(y[ND], ct[ND]), **diff_stats(n1 - n0, mcc1(y[ND], pred[ND]) - mcc1(y[ND], ct[ND]))}
            an1, an0 = d6.boot_auc(y[ND], p[ND], list(courts[ND]), reps=REPS), d6.boot_auc(y[ND], cts[ND], list(courts[ND]), reps=REPS)
            res["llm"]["dev_non_debt_auroc"] = {"auroc": float(d6.auc_weighted(y[ND], p[ND], np.ones(int(ND.sum())))), "minus_case_type": float(d6.auc_weighted(y[ND], p[ND], np.ones(int(ND.sum()))) - d6.auc_weighted(y[ND], cts[ND], np.ones(int(ND.sum())))), "ci95": ci(an1 - an0)}
        d = res["llm"]["dev_fully_contested"]
        L += ["", f"**LoRA-tuned Qwen2.5-1.5B, dev fully contested (n {d['n']}):** MCC {d['mcc']:+.3f}, case type {d['case_type_mcc']:+.3f}, difference {d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}), one-sided 95% upper {d['upper_one_sided_95']:+.3f}, p {d['p_two_sided']:.4f}; accuracy {100 * d['accuracy']:.1f}%, predicted-claimant share {100 * d['predicted_claimant_share']:.1f}%; AUROC {res['llm']['dev_fc_auroc']['auroc']:.3f} (minus case type {res['llm']['dev_fc_auroc']['minus_case_type']:+.3f}, {res['llm']['dev_fc_auroc']['ci95'][0]:+.3f} to {res['llm']['dev_fc_auroc']['ci95'][1]:+.3f})."]
        if "dev_non_debt" in res["llm"]:
            d = res["llm"]["dev_non_debt"]
            a = res["llm"]["dev_non_debt_auroc"]
            L.append(f"  Non-debt (n {d['n']}): MCC {d['mcc']:+.3f} vs case type {d['case_type_mcc']:+.3f}, difference {d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}); AUROC {a['auroc']:.3f}, minus case type {a['minus_case_type']:+.3f} ({a['ci95'][0]:+.3f} to {a['ci95'][1]:+.3f}).")
        # dev-wide threshold for application to held-out sets
        res["llm"]["dev_wide_threshold"] = best_threshold(p, y)
        for dirname in ("heldout_apts", "heldout_apts2"):
            pf = LLM / f"pred_{dirname}.json"
            if not pf.exists():
                L.append(f"  Held-out set {dirname}: no prediction file yet.")
                continue
            import scripts.heldout_apts_score as hs

            enc, ctm, _thr, _ = hs.dev_fits()
            pr = json.loads(pf.read_text(encoding="utf-8"))["prob"]
            out = rf.DATA / "paper1" / dirname
            Ld = {d["case_id"]: d for d in json.loads((out / "case_layers.json").read_text(encoding="utf-8"))}
            newx = hs.load_new_extracts(dirname)
            pcat = hs.predicted_categories(newx)
            rows = [Ld[i] for i in pr if i in Ld and i in newx]
            yy = np.array([d["y"] for d in rows], bool)
            cc = [d["complex"] for d in rows]
            pp = np.array([pr[d["case_id"]] for d in rows])
            base = ctm.predict(enc.transform(np.array([[str(pcat[d["case_id"]])] for d in rows]))).astype(bool)
            thr = res["llm"]["dev_wide_threshold"]
            bh = Boot(cc, reps=REPS)
            h1, h0 = bh.mcc(yy, pp > thr), bh.mcc(yy, base)
            res["llm"][dirname] = {"n": len(rows), "clusters": len(set(cc)), "threshold": thr, "mcc": mcc1(yy, pp > thr), "case_type_mcc": mcc1(yy, base), **diff_stats(h1 - h0, mcc1(yy, pp > thr) - mcc1(yy, base))}
            d = res["llm"][dirname]
            L.append(f"  Held-out {dirname} fully contested (n {d['n']}, {d['clusters']} courts, dev threshold {thr:.2f}): MCC {d['mcc']:+.3f}, case type {d['case_type_mcc']:+.3f}, difference {d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}), one-sided 95% upper {d['upper_one_sided_95']:+.3f}, p {d['p_two_sided']:.4f}.")
    else:
        L += ["", "LoRA out-of-fold file not present yet: not analysed."]
    (rf.OUT / "r17_analysis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (ROOT / "docs" / "paper" / "R17_ANALYSIS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
