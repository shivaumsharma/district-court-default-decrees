"""Post-hoc layers H0-H4 and the registered selection rule for the improved-system bundle (changelog entries of 23 Nov 2026, 21:15 and 23:15). DEV ONLY; no LLM call.
Reads data_cache/paper1/bundle_fast/predictions.json (stored outputs) and the dev labels of district_dev/predictions.json (v1 ending tag; decreed -> claimant, dismissed -> respondent).
Every H2/H3/H4 number is out of fold: the five court-grouped folds stored with each case, thresholds and stacks fitted on the other folds only.

Run (from backend/):  python -m scripts.paper1_bundle_posthoc
Output: data_cache/paper1/bundle_fast/POSTHOC.md and posthoc.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, ".")
DATA = Path(__file__).resolve().parent.parent / "data_cache"
OUT = DATA / "paper1" / "bundle_fast"
REPS, SEED = 4000, 11
HS = ["H0", "H1", "H2", "H3", "H4"]
HDESC = {"H0": "returned yes/no", "H1": "probability > 0.5", "H2": "probability, threshold chosen out of fold", "H3": "stack: logit(p) + case type", "H4": "stack: H3 + state + registration year"}


def mcc_arr(tp, tn, fp, fn):
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (tp * tn - fp * fn) / den, 0.0)


class Boot:
    """Court-cluster bootstrap over a fixed row set: one weight matrix shared by every statistic, so differences are PAIRED."""

    def __init__(self, courts: list[str], reps: int = REPS, seed: int = SEED):
        self.ucl = sorted(set(courts))
        self.ix = {c: i for i, c in enumerate(self.ucl)}
        self.cl = np.array([self.ix[c] for c in courts])
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(self.ucl), size=(reps, len(self.ucl)))
        self.W = np.stack([np.bincount(d, minlength=len(self.ucl)) for d in draws]).astype(float)

    def mcc(self, y: np.ndarray, p: np.ndarray) -> np.ndarray:
        k = len(self.ucl)
        parts = [np.bincount(self.cl, weights=w, minlength=k) for w in ((p & y), (~p & ~y), (p & ~y), (~p & y))]
        tp, tn, fp, fn = [self.W @ x for x in parts]
        return mcc_arr(tp, tn, fp, fn)


def mcc1(y, p):
    tp, tn, fp, fn = [float(x.sum()) for x in (p & y, ~p & ~y, p & ~y, ~p & y)]
    return float(mcc_arr(tp, tn, fp, fn))


def bal_acc(y, p):
    r1 = float((p & y).sum() / max(1, y.sum()))
    r0 = float((~p & ~y).sum() / max(1, (~y).sum()))
    return (r1 + r0) / 2


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def logit(p):
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1 - p))


def design(rows, with_state):
    cats = sorted({r["category"] for r in rows})
    sts = sorted({r["state"] for r in rows})
    X = []
    for r in rows:
        f = [logit(r["p"])] + [1.0 if r["category"] == c else 0.0 for c in cats]
        if with_state:
            f += [1.0 if r["state"] == s else 0.0 for s in sts] + [(r["year"] - 2018) / 5.0]
        X.append(f)
    return np.array(X)


def readouts(rows: list[dict]) -> dict[str, np.ndarray]:
    """H0..H4 predictions (bool arrays) for `rows` (each: p, b, y, contested, fold, category, state, year). Out of fold."""
    n = len(rows)
    out = {"H0": np.array([r["b"] for r in rows]), "H1": np.array([r["p"] > 0.5 for r in rows]),
           "H2": np.zeros(n, bool), "H3": np.zeros(n, bool), "H4": np.zeros(n, bool)}
    fold = np.array([r["fold"] for r in rows])
    for f in sorted(set(fold)):
        te, tr = np.where(fold == f)[0], np.where((fold != f))[0]
        trc = [i for i in tr if rows[i]["contested"]]
        if len(trc) < 20 or len({rows[i]["y"] for i in trc}) < 2:
            for h in ("H2", "H3", "H4"):
                out[h][te] = out["H1"][te]
            continue
        ytr = np.array([rows[i]["y"] for i in trc])
        ptr = np.array([rows[i]["p"] for i in trc])
        best_t, best = 0.5, -2.0
        for t in np.arange(0.05, 0.951, 0.01):
            m = mcc1(ytr, ptr > t)
            if m > best + 1e-12:
                best, best_t = m, float(t)
        out["H2"][te] = np.array([rows[i]["p"] > best_t for i in te])
        for h, ws in (("H3", False), ("H4", True)):
            sub = [rows[i] for i in trc]
            allr = [rows[i] for i in range(n)]
            Xall = design(allr, ws)
            Xtr = Xall[trc]
            m = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(Xtr, ytr)
            out[h][te] = m.predict(Xall[te]).astype(bool)
    return out


def complexity(passname: str, h: str) -> int:
    return HS.index(h) + (1 if passname in "BD" else 0) + (1 if passname in "CD" else 0)


def main() -> int:
    pred = json.loads((OUT / "predictions.json").read_text(encoding="utf-8"))
    dd = {c["case_id"]: c for c in json.loads((DATA / "paper1" / "district_dev" / "predictions.json").read_text(encoding="utf-8"))["cases"]}
    meta = {m["case_id"]: m for m in pred["cases"]}
    SUF = ""
    if "--exclude-flagged" in sys.argv:        # S2 sensitivity row: drop the cases whose DESCRIPTION states the outcome (fixed pattern list, scripts/paper1_s_checks.py)
        flagged = set(json.loads((DATA / "paper1" / "review_fixes" / "explicit_outcome_flagged_ids.json").read_text(encoding="utf-8")))
        meta = {k: m for k, m in meta.items() if k not in flagged}
        SUF = "_unflagged"
        print(f"excluding {len(pred['cases']) - len(meta)} flagged cases; {len(meta)} remain")
    base = {}
    for cid, m in meta.items():
        d = dd.get(cid, {})
        end = d.get("ending")
        base[cid] = {"case_id": cid, "category": m["category"], "court": m["court"], "fold": m["fold"], "state": d.get("state") or "?", "year": d.get("year") or 2020,
                     "contested": m["stratum"] == "contested" and end in ("decreed", "dismissed"), "y": True if end in ("ex_parte_decreed", "decreed") else (False if end == "dismissed" else None), "extract_ok": m["extract_ok"], "ending": end}
    res = {"note": "DEV ONLY; defined after development results were seen; selection rule fixed in the 23 Nov 2026 changelog before any result", "passes": {}, "cost_inr_excl_gst": pred.get("cost_inr_excl_gst")}
    common_ids = [cid for cid, b in base.items() if b["extract_ok"] and b["y"] is not None]
    # case-type LR comparator, out of fold on ALL dev contested cases with the same court folds
    from scripts import paper1_bundle as pb
    import scripts.paper1_district_dev as dev

    cases = dev.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    fold_of = pb.folds_by_court(cases)
    con_all = [c for c in cases if pb.contested_label(c) is not None]
    cats = sorted({c.get("category") or "?" for c in con_all})
    oh = lambda c: [1.0 if (c.get("category") or "?") == k else 0.0 for k in cats]  # noqa: E731
    ct_pred, ct_full = {}, {"y": [], "p": []}
    for f in range(5):
        tr = [c for c in con_all if fold_of[pb.court_of(c)] != f]
        te = [c for c in con_all if fold_of[pb.court_of(c)] == f]
        m = LogisticRegression(max_iter=2000, class_weight="balanced").fit([oh(c) for c in tr], [pb.contested_label(c) for c in tr])
        for c, p in zip(te, m.predict([oh(c) for c in te])):
            ct_pred[c["case_id"]] = bool(p)
            ct_full["y"].append(pb.contested_label(c))
            ct_full["p"].append(bool(p))
    res["case_type_lr_full_dev_contested_mcc"] = mcc1(np.array(ct_full["y"]), np.array(ct_full["p"]))
    reg = {}
    try:
        d2 = json.loads((DATA / "paper1" / "second_run_desc" / "predictions.json").read_text(encoding="utf-8"))
        for c, p in zip(d2["cases"], d2["predictions"]["d_zsr_at_filing"]):
            if isinstance(p, dict) and "claimant_prevailed_ai" in p:
                reg[c["case_id"]] = bool(p["claimant_prevailed_ai"])
    except Exception:  # noqa: BLE001
        pass

    def score(rows_ids, predfn, label):
        con = [i for i in rows_ids if base[i]["contested"]]
        ex = [i for i in rows_ids if base[i]["ending"] == "ex_parte_decreed"]
        yc = np.array([base[i]["y"] for i in con])
        pc = np.array([predfn(i) for i in con])
        out = {"label": label, "n_contested": len(con), "mcc": mcc1(yc, pc), "accuracy": float((pc == yc).mean()), "balanced_accuracy": bal_acc(yc, pc), "claimant_rate_predicted": float(pc.mean())}
        if ex:
            out["ex_parte_accuracy"] = float(np.mean([predfn(i) for i in ex]))
            out["n_ex_parte"] = len(ex)
        return out

    cand = {}
    for pn in "ABCD":
        preds = {k: v for k, v in (pred["predictions"].get(pn) or {}).items() if k in meta}
        ok = {cid: v for cid, v in preds.items() if isinstance(v, dict) and "claimant_win_probability" in v}
        res["passes"][pn] = {"calls_answered": len(ok), "rows_in_pass": len(preds)}
        rows = []
        for cid, v in ok.items():
            b = base[cid]
            if b["y"] is None:
                continue
            rows.append({**b, "p": float(v["claimant_win_probability"]), "b": bool(v["claimant_prevailed_ai"])})
        ro = readouts(rows)
        for h in HS:
            cand[(pn, h)] = {r["case_id"]: bool(ro[h][i]) for i, r in enumerate(rows)}
    # ---- selection on the common rows
    com = [i for i in common_ids if all(i in cand[(pn, "H0")] for pn in "ABCD")]
    com_con = [i for i in com if base[i]["contested"]]
    bt = Boot([base[i]["court"] for i in com_con])
    y = np.array([base[i]["y"] for i in com_con])
    stats = {}
    for (pn, h), pr in cand.items():
        p = np.array([pr[i] for i in com_con])
        bm = bt.mcc(y, p)
        stats[(pn, h)] = {"mcc": mcc1(y, p), "ci": ci(bm), "boot": bm, "complexity": complexity(pn, h), "row": score(com, lambda i, pr=pr: pr[i], f"{pn}+{h}")}
    p_ct = np.array([ct_pred[i] for i in com_con])
    ct_boot = bt.mcc(y, p_ct)
    res["common_rows"] = {"n": len(com), "contested": len(com_con), "ex_parte": len([i for i in com if base[i]["ending"] == "ex_parte_decreed"])}
    res["comparators_common_rows"] = {"case_type_lr_oof": {"mcc": mcc1(y, p_ct), "ci": ci(ct_boot), "row": score(com, lambda i: ct_pred.get(i, True), "case-type LR")},
                                      "always_claimant": {"mcc": 0.0, "row": score(com, lambda i: True, "always claimant")}}
    regr = [i for i in com_con if i in reg]
    if regr:
        res["comparators_common_rows"]["registered_d_zsr_at_filing"] = {"rows": len(regr), "mcc": mcc1(np.array([base[i]["y"] for i in regr]), np.array([reg[i] for i in regr]))}
    best = max(stats, key=lambda k: stats[k]["mcc"])
    pick = best
    simpler = [k for k in stats if stats[k]["complexity"] < stats[best]["complexity"]]
    ok_simple = []
    for k in simpler:
        d = stats[best]["boot"] - stats[k]["boot"]
        lo, hi = ci(d)
        if lo <= 0 <= hi:
            ok_simple.append((stats[k]["complexity"], -stats[k]["mcc"], k))
    if ok_simple:
        pick = sorted(ok_simple)[0][2]
    d_best_ct = ci(stats[pick]["boot"] - ct_boot)
    res["selection"] = {"best_by_mcc": "+".join(best), "selected_after_tie_rule": "+".join(pick), "selected_mcc": stats[pick]["mcc"], "selected_mcc_ci95": stats[pick]["ci"],
                        "difference_to_case_type_lr": stats[pick]["mcc"] - mcc1(y, p_ct), "difference_ci95": d_best_ct, "beats_case_type_lr_paired_ci_above_zero": d_best_ct[0] > 0,
                        "rule": "highest out-of-fold contested MCC on the common rows; a simpler candidate whose paired 95% interval to the best includes zero replaces it"}
    res["table_common_rows"] = {f"{pn}+{h}": {k: v for k, v in s["row"].items() if k != "label"} | {"mcc_ci95": s["ci"], "complexity": s["complexity"]} for (pn, h), s in stats.items()}
    # A and B on all 800 rows
    allr = {}
    for pn in "AB":
        ids = [i for i in cand[(pn, "H0")] if base[i]["y"] is not None]
        allr[pn] = {h: score(ids, lambda i, pr=cand[(pn, h)]: pr[i], f"{pn}+{h}") for h in HS}
    res["passes_A_B_all_800_rows"] = allr
    (OUT / f"posthoc{SUF}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    L = ["# Bundle on the fast subset (DEV only; out of fold; generated by `scripts/paper1_bundle_posthoc.py`)", "",
         f"Common rows (cases with a v2 extract): {res['common_rows']['n']} ({res['common_rows']['contested']} contested, {res['common_rows']['ex_parte']} ex parte). Cost: Rs {pred.get('cost_inr_excl_gst')} excl. GST.", "",
         "## Contested results on the common rows (court-cluster bootstrap, 4,000 replicates, seed 11)", "", "| candidate | contested MCC (95% CI) | contested accuracy | balanced accuracy | predicted claimant share | ex parte accuracy |", "|---|---|---|---|---|---|"]
    ctr = res["comparators_common_rows"]["case_type_lr_oof"]
    L.append(f"| case-type LR (out of fold) | {ctr['mcc']:+.3f} ({ctr['ci'][0]:+.3f} to {ctr['ci'][1]:+.3f}) | {100 * ctr['row']['accuracy']:.1f}% | {100 * ctr['row']['balanced_accuracy']:.1f}% | {100 * ctr['row']['claimant_rate_predicted']:.0f}% | {100 * ctr['row'].get('ex_parte_accuracy', float('nan')):.1f}% |")
    L.append(f"| always claimant | +0.000 | {100 * res['comparators_common_rows']['always_claimant']['row']['accuracy']:.1f}% | 50.0% | 100% | 100.0% |")
    for k, v in sorted(res["table_common_rows"].items(), key=lambda kv: -kv[1]["mcc"]):
        L.append(f"| {k} | {v['mcc']:+.3f} ({v['mcc_ci95'][0]:+.3f} to {v['mcc_ci95'][1]:+.3f}) | {100 * v['accuracy']:.1f}% | {100 * v['balanced_accuracy']:.1f}% | {100 * v['claimant_rate_predicted']:.0f}% | {100 * v.get('ex_parte_accuracy', float('nan')):.1f}% |")
    s = res["selection"]
    L += ["", f"**Selected (registered rule): {s['selected_after_tie_rule']}** (best by MCC: {s['best_by_mcc']}); MCC {s['selected_mcc']:+.3f}; difference to the case-type LR {s['difference_to_case_type_lr']:+.3f} (paired 95% interval {s['difference_ci95'][0]:+.3f} to {s['difference_ci95'][1]:+.3f}). "
          f"Beats the case-type LR with the interval above zero: **{'YES' if s['beats_case_type_lr_paired_ci_above_zero'] else 'NO'}** (the C4 gate for a full-dev run).", "", f"Case-type LR on all dev contested cases, same folds: MCC {res['case_type_lr_full_dev_contested_mcc']:+.3f}."]
    (OUT / f"POSTHOC{SUF}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
