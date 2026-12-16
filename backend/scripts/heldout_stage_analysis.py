"""Paper 1, exploratory: does the case's own hearing history add information over its type, on the 1,966 held-out rows? (entry E-STAGE-HELDOUT)

No call and no spend: uses the docket records already held from E-DOCKET-HELDOUT (data_cache/paper1/eci_docket/raw/, one per row).
Design: Paper 2's registered stage analysis (scripts/paper2_stage_analysis.py: same stage families, cutoff rule, features, models,
threshold 0.5 and court-cluster bootstrap), applied unchanged to the 1,966 answered fully contested H1+H2 rows (eci_docket_heldout.pooled_rows()).
Only two things differ, both fixed in the entry before running: (1) rows and labels are the held-out rows, with the predicted category the
paper's case-type baseline uses; (2) folds are 5 court-grouped folds (sorted courts, seeded shuffle 20261215, round-robin), because held-out
rows have no development fold. The hearing date is the docket's businessOnDate; rows on or after the decision date, and rows whose purpose
says disposed/judgment/order/decree/dismiss, are never used (Paper 2's rule). Exploratory: held-out rows have been scored before.

Run (from backend/):  python -E -X utf8 -m scripts.heldout_stage_analysis
Output: docs/paper/STAGE_HELDOUT.md and data_cache/paper1/eci_docket/stage_heldout.json
"""
from __future__ import annotations

import gzip
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import scripts.eci_docket_heldout as eh  # noqa: E402
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper2_stage_analysis as ps  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = eh.DATA / "paper1" / "eci_docket" / "stage_heldout.json"
DOC = ROOT / "docs" / "paper" / "STAGE_HELDOUT.md"
REG_TAG = "E-STAGE-HELDOUT: "


def record(case_id: str):
    p = eh.RAW / f"{case_id}.json.gz"
    if not p.exists():
        return None
    c = ((json.load(gzip.open(p, "rt", encoding="utf-8")).get("response") or {}).get("data") or {}).get("courtCaseData") or {}
    if not c.get("decisionDate"):
        return None
    hs = []
    for h in c.get("historyOfCaseHearings") or []:
        b = str(h.get("businessOnDate") or "")
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", b):
            hs.append({"business_date": f"{b[8:10]}-{b[5:7]}-{b[0:4]}", "purpose": h.get("purposeOfListing") or ""})
    fil = str(c.get("filingDate") or c.get("registrationDate") or "")
    return {"case_id": case_id, "date_of_decision": str(c["decisionDate"])[:10], "date_of_filing": fil[:10], "hearings": hs,
            "year": fil[:4] if fil[:4].isdigit() else str(c["decisionDate"])[:4]}


def folds_by_court(courts: list[str], k: int = 5) -> np.ndarray:
    u = sorted(set(courts))
    random.Random(20261215).shuffle(u)
    f = {c: i % k for i, c in enumerate(u)}
    return np.array([f[c] for c in courts])


def main() -> int:
    if REG_TAG not in eh.REG.read_text(encoding="utf-8"):
        print(f"REFUSED: no '{REG_TAG}' entry in PREREGISTRATION.md")
        return 3
    R = eh.pooled_rows()
    recs, rows = [], []
    for r in R:
        rec = record(r["id"])
        if rec is not None:
            recs.append(rec)
            rows.append(r)
    note = f"held-out rows {len(R)}; with a docket record and decision date {len(rows)}"
    y = np.array([r["y"] for r in rows])
    courts = [r["court"] for r in rows]
    folds = folds_by_court(courts)
    cat = np.array([[str(r["cat"])] for r in rows])
    state = np.array([["AP" if r["id"][3:5] == "AP" else "TS"] for r in rows])
    catstate = np.hstack([cat, state])
    year = np.array([[float(rec["date_of_filing"][:4]) if rec["date_of_filing"][:4].isdigit() else float(rec["year"])] for rec in recs])
    base = np.zeros(len(rows))
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        base[te] = ps.fit_predict("lr", cat[tr], np.zeros((len(tr), 0)), y[tr], cat[te], np.zeros((len(te), 0)))
    exparte = sum(1 for r in recs if any(re.search(r"EX[\s\-]?PARTE", h["purpose"], re.I) for h in r["hearings"]))
    res = {"note": note, "rows_with_an_ex_parte_hearing_purpose": exparte, "stages": {}}
    L = ["# Paper 1 hearing history vs case type on the held-out rows (exploratory; entry E-STAGE-HELDOUT)", "",
         f"{note}. Rows with an EX-PARTE hearing purpose: {exparte} (reported, not removed). Design: Paper 2's registered stage analysis, unchanged, "
         "on the answered fully contested H1+H2 rows; 5 court-grouped folds; baseline = case-type LR trained on the training folds.", "",
         "| stage | n | claimant rate | model | MCC (95% CI) | case type on the same rows | difference (paired 95% CI) | AUROC (95% CI) | AUROC case type |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, pat in [("filing", None)] + ps.FAMILIES:
        feats, idx = [], []
        for i, rec in enumerate(recs):
            f = [] if name == "filing" else ps.stage_features(rec, name, pat)
            if f is not None:
                feats.append(f)
                idx.append(i)
        sel = np.array(idx, int)
        if len(sel) < ps.MIN_N:
            L.append(f"| {name} | {len(sel)} | | not scored (fewer than {ps.MIN_N}) | | | | | |")
            continue
        stage_cols = np.array(feats, float).reshape(len(sel), -1) if name != "filing" else np.zeros((len(sel), 0))
        Xn, Xc, ys = np.hstack([year[sel], stage_cols]), catstate[sel], y[sel]
        row_res = {"n": int(len(sel)), "claimant_rate": float(ys.mean())}
        for kind in ("lr", "hgb"):
            p = np.full(len(sel), np.nan)
            for f in range(5):
                tr, te = np.where(folds[sel] != f)[0], np.where(folds[sel] == f)[0]
                if len(te) == 0 or len(set(ys[tr])) < 2:
                    continue
                p[te] = ps.fit_predict(kind, Xc[tr], Xn[tr], ys[tr], Xc[te], Xn[te])
            ok = ~np.isnan(p)
            pred, b = p[ok] > 0.5, base[sel][ok] > 0.5
            cs = [courts[i] for i in sel[ok]]
            bt = Boot(cs)
            m1, m0 = bt.mcc(ys[ok], pred), bt.mcc(ys[ok], b)
            a1, a0 = d6.boot_auc(ys[ok], p[ok], cs), d6.boot_auc(ys[ok], base[sel][ok], cs)
            r = {"n_scored": int(ok.sum()), "mcc": mcc1(ys[ok], pred), "mcc_ci95": ci(m1), "mcc_case_type": mcc1(ys[ok], b),
                 "diff": mcc1(ys[ok], pred) - mcc1(ys[ok], b), "diff_ci95": ci(m1 - m0),
                 "auroc": float(d6.auc_weighted(ys[ok], p[ok], np.ones(ok.sum()))), "auroc_ci95": ci(a1),
                 "auroc_case_type": float(d6.auc_weighted(ys[ok], base[sel][ok], np.ones(ok.sum()))), "auroc_diff_ci95": ci(a1 - a0)}
            row_res[kind] = r
            L.append(f"| {name} | {r['n_scored']} | {100 * ys.mean():.1f}% | {kind.upper()} | {r['mcc']:+.3f} ({r['mcc_ci95'][0]:+.3f} to {r['mcc_ci95'][1]:+.3f}) | "
                     f"{r['mcc_case_type']:+.3f} | {r['diff']:+.3f} ({r['diff_ci95'][0]:+.3f} to {r['diff_ci95'][1]:+.3f}) | "
                     f"{r['auroc']:.3f} ({r['auroc_ci95'][0]:.3f} to {r['auroc_ci95'][1]:.3f}) | {r['auroc_case_type']:.3f} |")
        res["stages"][name] = row_res
    L += ["", "Reading: one table, no tuning, no stage dropped. Exploratory: the held-out rows were scored before; not a confirmatory test."]
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    DOC.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
