"""R19 analysis (docs/paper/PREREGISTRATION.md, entry R19, 1 Dec 2026): three seeds (11, 12, 13) of the LoRA fine-tuned LLM against case type.
CPU only; reads stored outputs; no model call; no test-split id. Same procedure as scripts/r17_analysis.py, repeated per seed, plus H1 and H2 pooled.

  python -E -X utf8 -m scripts.r19_analysis     (from backend/)    Output: data_cache/paper1/review_fixes/r19_analysis.json, docs/paper/R19_RESULT.md
Reading rule (fixed before the runs): the statement 'the fine-tuned LLM is clearly below case type' is kept only if EVERY seed's H1+H2 one-sided 95% upper limit
for (MCC minus case type) is below 0; otherwise it becomes 'below case type on average, with seed range X'. All three seeds are reported; none is dropped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import scripts.heldout_apts_score as hs  # noqa: E402
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper1_review_fixes as rf  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402
from scripts.paper_v3_analyses import diff_stats  # noqa: E402
from scripts.r17_analysis import best_threshold, oof_threshold  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LLM = rf.DATA / "paper1" / "llm_lora"
REPS = 10000
SEEDS = (11, 12, 13)


def suffix(seed: int) -> str:
    return "" if seed == 11 else f"_seed{seed}"      # seed 11 is the registered R17(b) run (files without suffix)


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
    ct = np.array([bool(sup.case_type_oof(con, fcon, category_source="pre_decision")[i]["claimant_prevailed_ai"]) for i in ids])

    enc, ctm, _thr, _ = hs.dev_fits()
    sets = {}
    for dirname in ("heldout_apts", "heldout_apts2"):
        out = rf.DATA / "paper1" / dirname
        Ld = {d["case_id"]: d for d in json.loads((out / "case_layers.json").read_text(encoding="utf-8"))}
        newx = hs.load_new_extracts(dirname)
        pcat = hs.predicted_categories(newx)
        sets[dirname] = (Ld, newx, pcat)

    res = {"seeds": {}}
    L = ["# R19 result: three seeds of the LoRA fine-tuned LLM (Qwen2.5-1.5B-Instruct) against case type", "",
         "MCC minus case type, with paired court-cluster bootstrap (10,000 reps) 95% intervals and one-sided 95% upper limits. Threshold: chosen out of fold on dev for the dev row; one dev-wide threshold per seed for H1 and H2.", ""]
    for seed in SEEDS:
        sfx = suffix(seed)
        o = json.loads((LLM / f"oof{sfx}.json").read_text(encoding="utf-8"))
        p = np.array([o["prob"][i] for i in ids])
        pred = oof_threshold(p, y, fcon)
        bt = Boot(list(courts[K]), reps=REPS)
        b1, b0 = bt.mcc(y[K], pred[K]), bt.mcc(y[K], ct[K])
        r = {"dev": {"n": int(K.sum()), "mcc": mcc1(y[K], pred[K]), "case_type_mcc": mcc1(y[K], ct[K]), **diff_stats(b1 - b0, mcc1(y[K], pred[K]) - mcc1(y[K], ct[K]))}}
        thr = best_threshold(p, y)
        r["threshold"] = thr
        yy_all, pp_all, bb_all, cc_all = [], [], [], []
        for dirname, (Ld, newx, pcat) in sets.items():
            pr = json.loads((LLM / f"pred_{dirname}{sfx}.json").read_text(encoding="utf-8"))["prob"]
            rows = [Ld[i] for i in pr if i in Ld and i in newx]
            yy = np.array([d["y"] for d in rows], bool)
            cc = [d["complex"] for d in rows]
            pp = np.array([pr[d["case_id"]] for d in rows])
            base = ctm.predict(enc.transform(np.array([[str(pcat[d["case_id"]])] for d in rows]))).astype(bool)
            bh = Boot(cc, reps=REPS)
            h1, h0 = bh.mcc(yy, pp > thr), bh.mcc(yy, base)
            r[dirname] = {"n": len(rows), "mcc": mcc1(yy, pp > thr), "case_type_mcc": mcc1(yy, base), **diff_stats(h1 - h0, mcc1(yy, pp > thr) - mcc1(yy, base))}
            yy_all.append(yy); pp_all.append(pp > thr); bb_all.append(base); cc_all += cc
        yy, pp, bb = np.concatenate(yy_all), np.concatenate(pp_all), np.concatenate(bb_all)
        bp = Boot(cc_all, reps=REPS)
        p1, p0 = bp.mcc(yy, pp), bp.mcc(yy, bb)
        r["pooled_h1_h2"] = {"n": int(len(yy)), "mcc": mcc1(yy, pp), "case_type_mcc": mcc1(yy, bb), **diff_stats(p1 - p0, mcc1(yy, pp) - mcc1(yy, bb))}
        res["seeds"][str(seed)] = r
        L.append(f"**Seed {seed}** (dev-wide threshold {thr:.2f}; run seconds {o.get('seconds')}):")
        for key, label in (("dev", "dev fully contested"), ("heldout_apts", "H1"), ("heldout_apts2", "H2"), ("pooled_h1_h2", "H1+H2 pooled")):
            d = r[key]
            L.append(f"- {label} (n {d['n']}): MCC {d['mcc']:+.3f}, case type {d['case_type_mcc']:+.3f}, difference {d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}), one-sided 95% upper {d['upper_one_sided_95']:+.3f}, p {d['p_two_sided']:.4f}")
        L.append("")
    summ = {}
    for key, label in (("dev", "dev fully contested"), ("heldout_apts", "H1"), ("heldout_apts2", "H2"), ("pooled_h1_h2", "H1+H2 pooled")):
        ds = [res["seeds"][str(s)][key]["diff"] for s in SEEDS]
        summ[key] = {"mean_diff": float(np.mean(ds)), "range": [float(min(ds)), float(max(ds))]}
        L.append(f"**{label}:** mean difference over the three seeds {summ[key]['mean_diff']:+.3f}, range {summ[key]['range'][0]:+.3f} to {summ[key]['range'][1]:+.3f}.")
    res["summary"] = summ
    uppers = {s: res["seeds"][str(s)]["pooled_h1_h2"]["upper_one_sided_95"] for s in SEEDS}
    kept = all(u < 0 for u in uppers.values())
    res["reading_rule"] = {"upper_95_pooled_h1_h2_by_seed": uppers, "statement_kept": bool(kept)}
    L += ["", "**Reading rule (fixed before the runs):** statement 'clearly below case type' kept only if every seed's H1+H2 one-sided 95% upper limit is below 0. Upper limits: " + ", ".join(f"seed {s} {u:+.3f}" for s, u in uppers.items()) + f". Result: **{'KEPT' if kept else 'NOT KEPT (becomes: below case type on average, with the seed range above)'}**."]
    (rf.OUT / "r19_analysis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (ROOT / "docs" / "paper" / "R19_RESULT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
