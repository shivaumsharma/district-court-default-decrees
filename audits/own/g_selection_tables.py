"""G13, G14 and G19 (registration entry 'G13, G14 and G19', 30 Nov 2026): selection flow, rows without a text layer, and debt-recovery against non-debt rows, for H1 and H2.

Counts and stored predictions only. No model call, nothing rescored; H1 and H2 were scored once and nothing here replaces those results.
Run:  python -X utf8 audits/own/g_selection_tables.py        Output: audits/own/g_selection_tables.md and .json (consumed by audits/own/g_figures.py)
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACK = HERE.parents[1] / "backend"
os.chdir(BACK)
sys.path.insert(0, str(BACK))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import scripts.h2_run_score as h2  # noqa: E402
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper1_district_dev as dd  # noqa: E402
from a3_missing_extracts import wilson  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402
from scripts.row_set_guard import assert_same_rows  # noqa: E402

P1 = h2.DATA / "paper1"
DEBT = h2.DEBT
REPS = 10000
EXPECT = {"H1": {"english": 12020, "winner_task": 6986, "candidate_contested": 1499, "fully_contested": 675, "with_extract": 629},
          "H2": {"english": 26113, "winner_task": 14869, "candidate_contested": 3249, "fully_contested": 1458, "with_extract": 1337}}
PAPER_NONDEBT = {"H1": 0.052, "H2": 0.197, "H1+H2": 0.159}


def rate(rows):
    return float(np.mean([bool(r["y"]) for r in rows])) if rows else None


def main() -> int:
    out = {"flow": {}, "scanned": {}, "debt": {}, "default_vs_contested": {}}
    data = {}
    for name, d in (("H1", h2.DIR1), ("H2", h2.DIR2)):
        hs, L, newx, pcat, rows = h2.rows_for(d, False)
        layers = json.loads((P1 / d / "case_layers.json").read_text(encoding="utf-8"))
        eng = [r for r in layers if r.get("english")]
        win = [r for r in eng if r.get("doc_type") == "judgment" and r.get("y") is not None]
        exp_ = [r for r in win if r.get("v1") == "ex_parte_decreed"]
        cand = [r for r in win if r.get("v1") in hs.CONTESTED]
        fc = [r for r in cand if r.get("kept")]
        ids_x = {r["case_id"] for r in rows}
        fcx = [r for r in fc if r["case_id"] in ids_x]
        counts = {"english": len(eng), "winner_task": len(win), "candidate_contested": len(cand), "fully_contested": len(fc), "with_extract": len(fcx)}
        assert counts == EXPECT[name], f"{name}: counts do not reproduce Table 1: {counts} vs {EXPECT[name]}"
        flow = []
        for label, rr in (("English cases with text", eng), ("Winner-task judgments (decreed, ex parte decreed, dismissed)", win), ("  of which ex parte decrees (default)", exp_), ("  of which decreed or dismissed (candidate contested)", cand),
                          ("Fully contested", fc), ("Fully contested with a v2 extract", fcx)):
            ys = [r for r in rr if r.get("y") is not None]
            row = {"stage": label, "n": len(rr), "claimant_rate": rate(ys) if ys else None, "wilson": wilson(sum(bool(r["y"]) for r in ys), len(ys)) if ys else None}
            known = [r for r in rr if r["case_id"] in pcat]
            row["debt_share_among_rows_with_extract"] = (sum(1 for r in known if pcat[r["case_id"]] == DEBT) / len(known)) if known else None
            row["rows_with_extract"] = len(known)
            flow.append(row)
        out["flow"][name] = flow
        out["default_vs_contested"][name] = {"winner_task": len(win), "ex_parte": len(exp_), "ex_parte_share": len(exp_) / len(win), "candidate_contested": len(cand), "fully_contested": len(fc),
                                             "always_claimant_accuracy_winner_task": rate(win), "always_claimant_accuracy_candidate": rate(cand), "always_claimant_accuracy_fully_contested": rate(fc)}
        # G14: rows without a usable text layer
        by_state = {}
        with open(P1 / d / "scanned_by_court.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                st = r["court"].split("-")[0]
                b = by_state.setdefault(st, {"cases": 0, "under_200_chars": 0, "courts": 0, "courts_over_30pct": 0})
                n, u = int(r["cases"]), int(r["under_200_chars"])
                b["cases"] += n
                b["under_200_chars"] += u
                b["courts"] += 1
                b["courts_over_30pct"] += int(n > 0 and u / n > 0.30)
        out["scanned"][name] = by_state
        # G19: debt against non-debt
        enc, ctm, thr, _ = hs.dev_fits()
        ck = dd.Checkpoint(P1 / d / "chh2_checkpoint.jsonl")
        recs = []
        for r in rows:
            z = ck.get("C", r["case_id"])
            X = enc.transform(np.array([[str(pcat[r["case_id"]])]]))
            recs.append({"id": r["case_id"], "y": bool(r["y"]), "court": r["complex"], "debt": str(pcat[r["case_id"]]) == DEBT, "z": float(z["claimant_win_probability"]),
                         "ctb": bool(ctm.predict(X)[0]), "ct": float(ctm.predict_proba(X)[:, 1][0])})
        assert_same_rows({"rows with a v2 extract": [r["case_id"] for r in rows], "rows analysed": [r["id"] for r in recs]}, context=name)
        data[name] = (recs, thr)
    pooled = (data["H1"][0] + data["H2"][0], data["H1"][1])
    data["H1+H2"] = pooled

    def block(R, thr):
        y = np.array([r["y"] for r in R])
        courts = [r["court"] for r in R]
        if len(R) < 10 or len(set(y.tolist())) < 2:
            return {"n": len(R), "not_scored": True}
        bt = Boot(courts, reps=REPS)
        pr = np.array([r["z"] for r in R]) > thr
        base = np.array([r["ctb"] for r in R])
        b1, b0 = bt.mcc(y, pr), bt.mcc(y, base)
        zs, cs = np.array([r["z"] for r in R]), np.array([r["ct"] for r in R])
        ba, bb = d6.boot_auc(y, zs, courts, reps=REPS), d6.boot_auc(y, cs, courts, reps=REPS)
        a1, a0 = float(d6.auc_weighted(y, zs, np.ones(len(y)))), float(d6.auc_weighted(y, cs, np.ones(len(y))))
        return {"n": len(R), "courts": len(set(courts)), "claimant_rate": float(y.mean()), "mcc_sarvam": mcc1(y, pr), "mcc_case_type": mcc1(y, base), "mcc_diff": mcc1(y, pr) - mcc1(y, base),
                "mcc_diff_ci95": ci(b1 - b0), "auroc_sarvam": a1, "auroc_case_type": a0, "auroc_diff": a1 - a0, "auroc_diff_ci95": [float(np.nanpercentile(ba - bb, 2.5)), float(np.nanpercentile(ba - bb, 97.5))]}

    for name, (R, thr) in data.items():
        out["debt"][name] = {"debt_recovery": block([r for r in R if r["debt"]], thr), "non_debt": block([r for r in R if not r["debt"]], thr), "all": block(R, thr)}
        got = out["debt"][name]["non_debt"]["mcc_diff"]
        assert abs(got - PAPER_NONDEBT[name]) < 0.001, f"{name}: non-debt difference {got:+.4f} does not reproduce the paper's {PAPER_NONDEBT[name]:+.3f}"
    (HERE / "g_selection_tables.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    P = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    S = lambda x: f"{x:+.3f}"  # noqa: E731
    C = lambda a: f"{a[0]:+.3f} to {a[1]:+.3f}"  # noqa: E731
    L = ["# G13, G14 and G19: selection flow, rows without a text layer, debt against non-debt (H1 and H2)", "",
         "Generated by `audits/own/g_selection_tables.py` (registration entry 'G13, G14 and G19', 30 Nov 2026). Counts and stored predictions only; no model call; nothing rescored. Counts reproduce Table 1; the non-debt differences reproduce the paper (checked in the script).", "",
         "## G13. Selection flow (claimant rate with Wilson 95% interval; debt-recovery share by the pre-decision categoriser, among rows that have an extract)", ""]
    for name, flow in out["flow"].items():
        L += [f"### {name}", "", "| Stage | Rows | Claimant rate (Wilson) | Rows with an extract | Debt-recovery share of those |", "|---|---|---|---|---|"]
        for r in flow:
            cr = f"{P(r['claimant_rate'])} ({P(r['wilson'][0])} to {P(r['wilson'][1])})" if r["wilson"] else "n/a"
            L.append(f"| {r['stage']} | {r['n']:,} | {cr} | {r['rows_with_extract']:,} | {P(r['debt_share_among_rows_with_extract'])} |")
        L.append("")
    L += ["Default against contested (winner-task judgments):", "", "| Set | Winner-task | Ex parte decrees | Ex parte share | Always-claimant accuracy: winner-task | candidate contested | fully contested |", "|---|---|---|---|---|---|---|"]
    for name, v in out["default_vs_contested"].items():
        L.append(f"| {name} | {v['winner_task']:,} | {v['ex_parte']:,} | {P(v['ex_parte_share'])} | {P(v['always_claimant_accuracy_winner_task'])} | {P(v['always_claimant_accuracy_candidate'])} | {P(v['always_claimant_accuracy_fully_contested'])} |")
    L += ["", "## G14. Files without a usable text layer (under 200 characters; no OCR was run)", "", "| Set | State (court-code prefix: 2 = Andhra Pradesh, 29 = Telangana) | Cases | Under 200 characters | Share | Courts | Courts with more than 30% |", "|---|---|---|---|---|---|---|"]
    for name, bs in out["scanned"].items():
        for st, v in sorted(bs.items()):
            L.append(f"| {name} | {st} | {v['cases']:,} | {v['under_200_chars']:,} | {P(v['under_200_chars'] / v['cases'])} | {v['courts']} | {v['courts_over_30pct']} |")
    L += ["", "## G19. Debt recovery against non-debt (Sarvam frozen prompt minus case type; court-cluster paired bootstrap, 10,000 replicates)", "",
          "| Set | Rows | n (courts) | Claimant rate | MCC: Sarvam | MCC: case type | Difference (95% CI) | AUROC difference (95% CI) |", "|---|---|---|---|---|---|---|---|"]
    for name, v in out["debt"].items():
        for key, lab in (("debt_recovery", "debt recovery"), ("non_debt", "non-debt"), ("all", "all fully contested")):
            b = v[key]
            if b.get("not_scored"):
                L.append(f"| {name} | {lab} | {b['n']} | not scored | | | | |")
                continue
            L.append(f"| {name} | {lab} | {b['n']:,} ({b['courts']}) | {P(b['claimant_rate'])} | {S(b['mcc_sarvam'])} | {S(b['mcc_case_type'])} | {S(b['mcc_diff'])} ({C(b['mcc_diff_ci95'])}) | {S(b['auroc_diff'])} ({C(b['auroc_diff_ci95'])}) |")
    L += ["", "Not claimed: that debt recovery explains the null; the debt rows are not a causal contrast and the category is an automatic rule. No decision rule is attached.", ""]
    (HERE / "g_selection_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
