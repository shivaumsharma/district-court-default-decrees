"""R18 (entry 'R18', rule: arm C replaces the dev frozen-prompt row): score the clean-category dev rerun (arm C) exactly like the dev row of paper_v3_analyses.py:
per-fold thresholds chosen on the TRAINING folds' rows (scripts.paper1_stress.h2) with the registered court folds, paired court-cluster bootstrap against case type (CT1).
Difference from the old row: arm C has probabilities only for the 1,861 fully contested rows, so thresholds are chosen on the training folds' FULLY CONTESTED rows (train_mask). The old prompt is scored the
same way for comparison. CPU only; no model call.

  python -X utf8 -m scripts.arms_dev_row            (prints both rows)
  python -X utf8 -m scripts.arms_dev_row --apply    (writes arm C into review_fixes/paper_v3_analyses.json, keeping a backup; then rerun scripts.paper_v3_macros)
"""
from __future__ import annotations

import json
import shutil
import sys

import numpy as np

sys.path.insert(0, ".")
import scripts.arms_run as ar  # noqa: E402
import scripts.paper1_bundle as pb  # noqa: E402
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper1_district_dev as dd  # noqa: E402
import scripts.paper1_review_fixes as rf  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402
from scripts.paper1_stress import h2  # noqa: E402
from scripts.paper_v3_analyses import REPS, DATA, diff_stats  # noqa: E402


def main(apply: bool) -> int:
    sup, an = rf.sup, rf.an
    v, ctx = rf.load_view("v1")
    folds = np.array(ctx["folds"])
    idx = [i for i, r in enumerate(v) if r["ending"] in an.CONTESTED]
    con = [v[i] for i in idx]
    ids = [r["case_id"] for r in con]
    y = np.array([bool(r["y"]) for r in con])
    courts = np.array([r["court"] for r in con], dtype=object)
    fcj = json.loads((d6.OUT / "fully_contested.json").read_text(encoding="utf-8"))["cases"]
    K = np.array([bool(fcj[i]["kept"]) for i in ids])
    assert K.sum() == 1861
    ct_o = sup.case_type_oof(con, folds[idx], category_source="pre_decision")
    ct = np.array([bool(ct_o[i]["claimant_prevailed_ai"]) for i in ids])
    cases = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    rr = pb.folds_by_court(cases)
    court_pb = {c["case_id"]: pb.court_of(c) for c in cases}
    bfold = np.array([rr[court_pb[i]] for i in ids])
    old = d6.load_probs()
    p_old = np.array([old[i]["claimant_win_probability"] for i in ids])
    armc = ar.load_arm("c_dev")
    p_c = np.array([armc[i]["claimant_win_probability"] if i in armc else np.nan for i in ids])
    assert not np.isnan(p_c[K]).any()
    p_c = np.where(np.isnan(p_c), p_old, p_c)

    def row(p, label):
        pred, thr = h2(p, y, bfold, train_mask=K)
        m = K
        bt = Boot(list(courts[m]), reps=REPS)
        b1, b0 = bt.mcc(y[m], pred[m]), bt.mcc(y[m], ct[m])
        out = {"n": int(m.sum()), "clusters": len(set(courts[m])), "mcc": mcc1(y[m], pred[m]), "mcc_ci95": ci(b1), "case_type_mcc": mcc1(y[m], ct[m]), "case_type_ci95": ci(b0),
               **diff_stats(b1 - b0, mcc1(y[m], pred[m]) - mcc1(y[m], ct[m]))}
        print(f"{label}: MCC {out['mcc']:+.3f} ({out['mcc_ci95'][0]:+.3f} to {out['mcc_ci95'][1]:+.3f}); case type {out['case_type_mcc']:+.3f}; diff {out['diff']:+.3f} ({out['ci95'][0]:+.3f} to {out['ci95'][1]:+.3f}); upper {out['upper_one_sided_95']:+.3f}; p {out['p_two_sided']:.3f}")
        return out

    r_old = row(p_old, "old dev prompt, thresholds on FC training-fold rows")
    r_c = row(p_c, "arm C (clean category), thresholds on FC training-fold rows")
    if apply:
        f = rf.OUT / "paper_v3_analyses.json"
        shutil.copy(f, f.with_suffix(".json.bak_before_R18"))
        d = json.loads(f.read_text(encoding="utf-8"))
        keep = {k: d["dev"]["fully_contested"]["C+H2, sarvam-105b"][k] for k in ("p_holm",) if k in d["dev"]["fully_contested"]["C+H2, sarvam-105b"]}
        d["dev"]["fully_contested"]["C+H2, sarvam-105b"] = {**r_c, "R18": "arm C (clean-category rerun); the old row is kept in the backup file"}
        f.write_text(json.dumps(d, indent=1, default=float), encoding="utf-8")
        print("applied; backup:", f.with_suffix(".json.bak_before_R18").name, "(rerun scripts.paper_v3_macros so the Holm table is recomputed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main("--apply" in sys.argv))
