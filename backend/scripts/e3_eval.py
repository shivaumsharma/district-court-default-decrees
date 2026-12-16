"""E3 scoring (24 Nov 2026; plan in docs/paper/PREREGISTRATION.md, 01:20 entry): the local models' frozen C+H2 outputs on the fully contested registered dev rows. DEV ONLY; no model call.
For each model output file: usable-answer share, then the frozen out-of-fold threshold procedure (H2: threshold on the training folds' rows, round-robin court folds), contested MCC with the court-cluster bootstrap,
the paired difference to the canonical case-type LR on the SAME rows, and AUROC with its paired interval. A partial run is scored on the rows it has and says so.

Run (from backend/):  python -m scripts.e3_eval
Output: docs/paper/E3_MODEL_SCALE.md and data_cache/paper1/e3/e3_eval.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper1_review_fixes as rf  # noqa: E402
from scripts import canonical as C  # noqa: E402
from scripts import paper1_bundle as pb  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
E3 = rf.DATA / "paper1" / "e3"
MODELS = [("llama3.1:8b", "llama3.1_8b", "8B (mid-size)"), ("qwen2.5:14b", "qwen2.5_14b", "14B (largest that fits)"),
          ("openai/gpt-oss-120b", "gpt-oss-120b", "120B, Groq free tier, reasoning model")]


def parse(text: str):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        o = json.loads(m.group(0))
        p, b = float(o.get("claimant_win_probability")), o.get("claimant_prevails")
        return (p, b) if isinstance(b, bool) and 0 <= p <= 1 else None
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    v, ctx = rf.load_view("v1")
    folds = np.array(ctx["folds"])
    idx = [i for i, r in enumerate(v) if r["ending"] in rf.an.CONTESTED]
    con = [v[i] for i in idx]
    ct = d6.casetype_scores(con, folds[idx])
    ct_pred = {r["case_id"]: s > 0.5 for r, s in zip(con, ct)}
    ct_score = {r["case_id"]: s for r, s in zip(con, ct)}
    ids = json.loads((E3 / "ids_fc.json").read_text(encoding="utf-8"))
    ydict = {r["case_id"]: (bool(r["y"]), r["court"]) for r in con}
    import scripts.paper1_district_dev as dd

    cases = dd.load_dev_district(rf.DATA / "heldout_manifest_all.json", rf.DATA / "eval_judgments_with_signals.json", rf.DATA / "indiankanoon")
    rr = pb.folds_by_court(cases)
    court_pb = {c["case_id"]: pb.court_of(c) for c in cases}
    res = {"models": {}}
    for tag, slug, label in MODELS:
        f = E3 / f"out_{slug}.jsonl"
        if not f.exists():
            res["models"][tag] = {"label": label, "status": "no output file (not run or not finished)"}
            continue
        got, n_lines = {}, 0
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                n_lines += 1
                r = json.loads(x)
                pr = parse(r.get("text"))
                if pr and r["key"] in ydict:
                    got[r["key"]] = pr
        rows = [k for k in got if k in ydict]
        if len(rows) < 60:
            res["models"][tag] = {"label": label, "status": f"too few usable answers ({len(rows)})"}
            continue
        fold = {k: rr[court_pb[k]] for k in rows}
        try:
            C.check_folds([court_pb[k] for k in rows], [fold[k] for k in rows])
        except ValueError as e:   # a partial run whose rows miss a fold cannot use the frozen out-of-fold threshold: report it, do not patch
            res["models"][tag] = {"label": label, "status": f"cannot be scored yet ({len(rows)} usable rows): {e}"}
            continue
        p = np.array([got[k][0] for k in rows])
        yb = np.array([ydict[k][0] for k in rows])
        fo = np.array([fold[k] for k in rows])
        pred = np.zeros(len(rows), bool)
        for ff in sorted(set(fo)):
            tr, te = np.where(fo != ff)[0], np.where(fo == ff)[0]
            bt_, bs = 0.5, -2.0
            for t in np.arange(0.05, 0.951, 0.01):
                m = mcc1(yb[tr], p[tr] > t)
                if m > bs + 1e-12:
                    bs, bt_ = m, float(t)
            pred[te] = p[te] > bt_
        courts = [ydict[k][1] for k in rows]
        bt = Boot(courts)
        base = np.array([ct_pred[k] for k in rows])
        s_ct = np.array([ct_score[k] for k in rows])
        b1, b0 = bt.mcc(yb, pred), bt.mcc(yb, base)
        a1, a0 = d6.boot_auc(yb, p, courts), d6.boot_auc(yb, s_ct, courts)
        res["models"][tag] = {"label": label, "status": "complete" if len(rows) >= len(ids) * 0.97 else "partial", "rows_in_plan": len(ids), "output_lines": n_lines, "usable": len(rows), "usable_share_of_lines": len(rows) / max(1, n_lines),
                              "claimant_rate": float(yb.mean()), "mcc_H2": mcc1(yb, pred), "mcc_H2_ci95": ci(b1), "mcc_case_type": mcc1(yb, base), "difference": mcc1(yb, pred) - mcc1(yb, base), "difference_ci95": ci(b1 - b0),
                              "auroc": float(d6.auc_weighted(yb, p, np.ones(len(yb)))), "auroc_ci95": ci(a1), "auroc_case_type": float(d6.auc_weighted(yb, s_ct, np.ones(len(yb)))), "auroc_difference_ci95": ci(a1 - a0)}
    (E3 / "e3_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# E3: model scale with the FROZEN C+H2 prompt on the fully contested registered dev rows (DEV; local models; out-of-fold threshold)", "",
         "Sarvam sarvam-105b reference (full-dev run, same prompt, fully contested n=1,861): contested MCC +0.261 (95% CI +0.183 to +0.333); case-type LR +0.284; paired difference -0.024 (-0.045 to +0.001); AUROC 0.694 against 0.677 for case type (difference +0.017, -0.014 to +0.050).", "",
         "| model | status | rows | usable answers | contested MCC (95% CI) | case type on the same rows | difference (paired 95% CI) | AUROC (95% CI) | AUROC case type |", "|---|---|---|---|---|---|---|---|---|"]
    for tag, d in res["models"].items():
        if "mcc_H2" not in d:
            L.append(f"| {tag} ({d['label']}) | {d['status']} | | | | | | | |")
            continue
        L.append(f"| {tag} ({d['label']}) | {d['status']} | {d['usable']:,} of {d['rows_in_plan']:,} | {100 * d['usable_share_of_lines']:.1f}% | {d['mcc_H2']:+.3f} ({d['mcc_H2_ci95'][0]:+.3f} to {d['mcc_H2_ci95'][1]:+.3f}) | {d['mcc_case_type']:+.3f} | {d['difference']:+.3f} ({d['difference_ci95'][0]:+.3f} to {d['difference_ci95'][1]:+.3f}) | {d['auroc']:.3f} ({d['auroc_ci95'][0]:.3f} to {d['auroc_ci95'][1]:.3f}) | {d['auroc_case_type']:.3f} |")
    L += ["", "Not run: models of 30B to 70B (a 32B model at 4-bit needs about 20 GB; this machine has 15.7 GB of RAM and 6 GB of VRAM); the all-contested set (the local models ran on the fully contested rows only); frontier closed models (FRONTIER_CAP = Rs 0): sample ids `data_cache/paper1/e3/frontier_sample_500_ids.json` and prompt file `inputs_fc_all.jsonl` are ready, with an estimated 0.91 million input tokens and 0.03 million output tokens for 500 cases per provider; multiply by the provider's price."]
    (ROOT / "docs" / "paper" / "E3_MODEL_SCALE.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
