"""Stress and validity analyses S-A to S-G (24 Nov 2026; design in docs/paper/PREREGISTRATION.md, 16:50 entry). DEV ONLY; no model call; no test case; nothing tuned.

Run (from backend/):  python -m scripts.paper1_stress
Output: data_cache/paper1/review_fixes/stress.json (counts and statistics only) and time_split.json (ids of the time split). Re-run after the GPU jobs of scripts.paper1_scaling_bert to add their rows.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper1_review_fixes as rf  # noqa: E402
import scripts.paper1_supervised_both_ways as bw  # noqa: E402
from scripts import canonical as C  # noqa: E402
from scripts import paper1_bundle as pb  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402

sup, an, OUT, DATA = rf.sup, rf.an, rf.OUT, rf.DATA
SEED = 11
GRID = np.arange(0.05, 0.951, 0.01)


def _b(p) -> bool:
    return bool(p["claimant_prevailed_ai"]) if isinstance(p, dict) else bool(p)


# ---------------------------------------------------------------- S-B ceiling
def _mcc4(tp, fp, fn, tn) -> float:
    d = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / d) if d > 0 else 0.0


def ceiling(pi: float, a: float, mode: str) -> float:
    """MCC of a perfect predictor of the TRUE outcome, scored against labels with overall accuracy a; pi = claimant rate (taken as the true rate; an approximation)."""
    if mode == "symmetric":
        e1 = e0 = 1 - a
    elif mode == "claimant_labelled_respondent":
        e1, e0 = (1 - a) / pi, 0.0
    else:
        e1, e0 = 0.0, (1 - a) / (1 - pi)
    return _mcc4(pi * (1 - e1), pi * e1, (1 - pi) * e0, (1 - pi) * (1 - e0))


# ---------------------------------------------------------------- helpers
def cboot_mean(x: np.ndarray, courts: list[str], reps: int = 4000, seed: int = SEED) -> list[float]:
    ucl = sorted(set(courts))
    ix = {c: i for i, c in enumerate(ucl)}
    cl = np.array([ix[c] for c in courts])
    rng = np.random.default_rng(seed)
    s = np.bincount(cl, weights=x.astype(float), minlength=len(ucl))
    n = np.bincount(cl, minlength=len(ucl)).astype(float)
    d = rng.integers(0, len(ucl), size=(reps, len(ucl)))
    W = np.stack([np.bincount(r, minlength=len(ucl)) for r in d]).astype(float)
    return ci((W @ s) / (W @ n))


def sub_fp(fp, folds, frac):
    def g(tr, te, y, w):
        k = int(folds[te[0]])
        if frac < 1.0:
            tr = np.sort(np.random.RandomState(SEED + k).choice(tr, int(round(frac * len(tr))), replace=False))
        return fp(tr, te, y, w)
    return g


def casetype_fp(rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder

    cats = np.array([[str(r.get("category"))] for r in rows])

    def fp(tr, te, y, w):
        enc = OneHotEncoder(handle_unknown="ignore").fit(cats[tr])
        m = LogisticRegression(class_weight="balanced", C=1.0, solver="liblinear").fit(enc.transform(cats[tr]), y[tr], sample_weight=w[tr])
        return m.predict(enc.transform(cats[te]))
    return fp


def tfidf_l1_fp(texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    def fp(tr, te, y, w):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True, stop_words="english")
        m = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", solver="liblinear")
        return m.fit(vec.fit_transform([texts[i] for i in tr]), y[tr], sample_weight=w[tr]).predict(vec.transform([texts[i] for i in te]))
    return fp


def h2(p: np.ndarray, y: np.ndarray, fold: np.ndarray, train_mask: np.ndarray | None = None):
    """Frozen H2: per fold, the threshold maximising MCC on the training folds' rows (optionally only rows in train_mask); returns predictions and the per-row threshold."""
    pred, thr = np.zeros(len(p), bool), np.zeros(len(p))
    for f in sorted(set(fold)):
        tr = np.where((fold != f) & (train_mask if train_mask is not None else True))[0]
        te = np.where(fold == f)[0]
        bt, bs = 0.5, -2.0
        for t in GRID:
            m = mcc1(y[tr], p[tr] > t)
            if m > bs + 1e-12:
                bs, bt = m, float(t)
        pred[te], thr[te] = p[te] > bt, bt
    return pred, thr


def stat(y, pred, courts, ref_pred=None, ref_boot=None):
    bt = Boot(courts)
    b = bt.mcc(y, pred)
    out = {"n": int(len(y)), "claimant_rate": float(y.mean()), "mcc": mcc1(y, pred), "mcc_ci95": ci(b)}
    if ref_pred is not None:
        b0 = bt.mcc(y, ref_pred)
        out["diff_to_case_type"], out["diff_ci95"] = mcc1(y, pred) - mcc1(y, ref_pred), ci(b - b0)
    return out


def selective(conf_a, pred_a, conf_b, pred_b, y, courts, qs, reps=2000, seed=SEED):
    """MCC on the share q of rows each model is most confident about (rows reselected in every cluster resample); returns per q: each model's MCC and the paired difference a - b."""
    ucl = sorted(set(courts))
    ix = {c: i for i, c in enumerate(ucl)}
    cl = np.array([ix[c] for c in courts])
    rng = np.random.default_rng(seed)
    jit = rng.random(len(y)) * 1e-9
    W = np.stack([np.bincount(r, minlength=len(ucl)) for r in rng.integers(0, len(ucl), size=(reps, len(ucl)))]).astype(float)
    Wr = W[:, cl]
    res = {}

    def one(conf, pred, q, wr=None):
        order = np.argsort(-(conf + jit))
        w = (Wr if wr is None else wr)[:, order]
        cum = np.cumsum(w, axis=1)
        tot = cum[:, -1:]
        take = np.clip((q * tot - (cum - w)) / np.where(w > 0, w, 1), 0, 1) * (w > 0)
        ww = w * take
        yo, po = y[order], pred[order]
        tp, tn, fp, fn = [(ww * m[None, :]).sum(1) for m in (po & yo, ~po & ~yo, po & ~yo, ~po & yo)]
        d = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return np.where(d > 0, (tp * tn - fp * fn) / np.where(d > 0, d, 1), 0.0)

    def point(conf, pred, q):
        order = np.argsort(-(conf + jit))
        k = int(round(q * len(y)))
        sel = order[:k]
        return mcc1(y[sel], pred[sel]), k

    for q in qs:
        ba, bb = one(conf_a, pred_a, q), one(conf_b, pred_b, q)
        ma, ka = point(conf_a, pred_a, q)
        mb, kb = point(conf_b, pred_b, q)
        res[f"{int(q * 100)}%"] = {"rows_answered": ka, "a_mcc": ma, "a_ci95": ci(ba), "b_mcc": mb, "b_ci95": ci(bb), "diff_a_minus_b": ma - mb, "diff_ci95": ci(ba - bb)}
    return res


# ---------------------------------------------------------------- main
def main() -> int:
    v, ctx = rf.load_view("v1")
    folds, desc, meta, raw = np.array(ctx["folds"]), ctx["desc"], ctx["meta"], ctx["raw"]
    idx = [i for i, r in enumerate(v) if r["ending"] in an.CONTESTED]
    con = [v[i] for i in idx]
    fcon = folds[idx]
    ids = [r["case_id"] for r in con]
    y = np.array([bool(r["y"]) for r in con])
    courts = [r["court"] for r in con]
    t_con = [desc[i] for i in ids]
    fcj = json.loads((OUT / "fully_contested.json").read_text(encoding="utf-8"))["cases"]
    fl = {k: fcj[k] for k in ids}
    A = np.array([bool(fl[i]["A"]) for i in ids])
    B = np.array([bool(fl[i]["B"]) for i in ids])
    Cc = np.array([bool(fl[i]["C"]) for i in ids])
    K = np.array([bool(fl[i]["kept"]) for i in ids])
    res = {"n_contested": len(ids), "n_fully_contested": int(K.sum())}
    assert K.sum() == 1861, K.sum()

    # models (all trained on contested rows only, registered folds)
    ct = {k: _b(p) for k, p in sup.case_type_oof(con, fcon).items()}
    po = {k: _b(p) for k, p in sup.procedure_only_oof(con, raw, fcon).items()}
    tf = {k: _b(p) for k, p in bw.tfidf_cfg(con, t_con, fcon, "L1").items()}
    bert = {k: _b(p) for k, p in json.loads((sup.OUT / "inlegalbert_description_v1_contested.json").read_text(encoding="utf-8"))["predictions"].items()}
    ct_score = np.array(d6.casetype_scores(con, fcon))
    probs = d6.load_probs()
    p = np.array([probs[i]["claimant_win_probability"] for i in ids])
    import scripts.paper1_district_dev as dd

    cases = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    rr = pb.folds_by_court(cases)
    court_pb = {c["case_id"]: pb.court_of(c) for c in cases}
    bfold = np.array([rr[court_pb[i]] for i in ids])
    C.check_folds([court_pb[i] for i in ids], list(bfold))
    ch_pred, ch_thr = h2(p, y, bfold)
    ch_pred_fc, _ = h2(p, y, bfold, train_mask=K)
    M = {"case type LR": np.array([ct[i] for i in ids]), "procedure-only LR": np.array([po[i] for i in ids]), "TF-IDF class-balanced": np.array([tf[i] for i in ids]),
         "InLegalBERT (descriptions)": np.array([bert[i] for i in ids]), "C+H2 (sarvam-105b)": ch_pred}
    ref = M["case type LR"]
    res["check_reproduces_earlier_numbers"] = {"case_type_fc_mcc": mcc1(y[K], ref[K]), "C+H2_fc_mcc_threshold_on_all_contested_rows": mcc1(y[K], ch_pred[K]),
                                               "C+H2_fc_mcc_threshold_on_fc_rows_only (the E3 way)": mcc1(y[K], ch_pred_fc[K]), "reported_earlier": {"case_type": 0.284, "C+H2": 0.261}}
    print(json.dumps(res["check_reproduces_earlier_numbers"]), flush=True)

    # ---- S-A definition stress test
    yv2 = np.array([bool(r["y_v2"]) if r.get("y_v2") is not None else bool(r["y"]) for r in con])
    in_v2 = np.array([r.get("ending_v2") in an.CONTESTED for r in con])
    subsets = {"all contested (v1 tags)": (np.ones(len(ids), bool), y), "contested under v2 tags (scored against the v2 label)": (in_v2, yv2),
               "A: appearance flag true": (A, y), "B: written statement or defendant witness or exhibits": (B, y), "A and B": (A & B, y),
               "C: no absence cue": (Cc, y), "A and C": (A & Cc, y), "A and B and C (fully contested, registered)": (K, y)}
    res["S_A_definitions"] = {}
    for name, (mask, lab) in subsets.items():
        d = {"n": int(mask.sum()), "claimant_rate": float(lab[mask].mean()), "models": {}}
        for mname, pr in M.items():
            d["models"][mname] = stat(lab[mask], pr[mask], [courts[i] for i in np.where(mask)[0]], None if mname == "case type LR" else ref[mask])
        res["S_A_definitions"][name] = d
        print("S-A", name, d["n"], {k: round(m["mcc"], 3) for k, m in d["models"].items()}, flush=True)
    res["S_A_not_computable"] = "dropping mixed-defendant cases: no party structure is stored and names are never stored"

    # ---- S-B ceiling
    pis = {"fully contested": float(y[K].mean()), "all contested": float(y.mean())}
    res["S_B_ceiling"] = {nm: {f"a={a}": {m: ceiling(pi, a, m) for m in ("symmetric", "claimant_labelled_respondent", "respondent_labelled_claimant")} for a in (0.90, 0.932, 0.96, 0.98)} for nm, pi in pis.items()}
    res["S_B_ceiling"]["claimant_rates"] = pis

    # ---- S-C Priest-Klein
    pk = {}
    for nm, mask in (("fully contested", K), ("all contested", np.ones(len(ids), bool))):
        cl = [courts[i] for i in np.where(mask)[0]]
        pk[nm] = {"n": int(mask.sum()), "claimant_rate": float(y[mask].mean()), "ci95": cboot_mean(y[mask], cl), "courts": len(set(cl))}
        st = defaultdict(list)
        for i in np.where(mask)[0]:
            st[meta[ids[i]]["state"]].append(i)
        pk[nm]["by_state"] = {s: {"n": len(ix), "rate": float(y[ix].mean()), "ci95": cboot_mean(y[ix], [courts[i] for i in ix])} for s, ix in st.items()}
    cat = defaultdict(list)
    for i in np.where(K)[0]:
        cat[str(con[i].get("category"))].append(i)
    big = {c: ix for c, ix in cat.items() if len(ix) >= 30}
    pk["by_category_fc"] = {c: {"n": len(ix), "rate": float(y[ix].mean()), "ci95": cboot_mean(y[ix], [courts[i] for i in ix])} for c, ix in sorted(big.items(), key=lambda kv: -len(kv[1]))}
    from scipy.stats import chi2_contingency

    tab = np.array([[y[ix].sum(), (~y[ix]).sum()] for ix in big.values()])
    chi, pv, dof, _ = chi2_contingency(tab)
    pk["heterogeneity_chi2_ignoring_clusters"] = {"chi2": float(chi), "dof": int(dof), "p": float(pv), "categories": len(big), "rows_in_them": int(tab.sum()), "range_of_rates": [float(min(c["rate"] for c in pk["by_category_fc"].values())), float(max(c["rate"] for c in pk["by_category_fc"].values()))]}
    res["S_C_priest_klein"] = pk

    # ---- S-D data scaling (CPU models; BERT rows added from the stored GPU runs)
    sc = {}
    fps = {"case type LR": casetype_fp(con), "TF-IDF class-balanced": tfidf_l1_fp(t_con)}
    for fr in (0.25, 0.5, 1.0):
        sc[f"{int(fr * 100)}%"] = {}
        for mname, fp in fps.items():
            pr = sup._oof(con, fcon, sub_fp(fp, fcon, fr))
            pa = np.array([_b(pr[i]) for i in ids])
            sc[f"{int(fr * 100)}%"][mname] = stat(y[K], pa[K], [courts[i] for i in np.where(K)[0]], None if mname == "case type LR" else None)
            sc[f"{int(fr * 100)}%"][mname]["_pred"] = pa
    for fr, nm in ((0.25, "frac25"), (0.5, "frac50")):
        f = sup.OUT / f"inlegalbert_description_v1_contested_{nm}.json"
        if f.exists():
            pr = json.loads(f.read_text(encoding="utf-8"))["predictions"]
            pa = np.array([_b(pr[i]) for i in ids])
            sc[f"{int(fr * 100)}%"]["InLegalBERT (descriptions)"] = stat(y[K], pa[K], [courts[i] for i in np.where(K)[0]], ref[K])
    sc["100%"]["InLegalBERT (descriptions)"] = stat(y[K], M["InLegalBERT (descriptions)"][K], [courts[i] for i in np.where(K)[0]], ref[K])
    bk = Boot([courts[i] for i in np.where(K)[0]])
    if "InLegalBERT (descriptions)" in sc["25%"]:
        b25 = bk.mcc(y[K], np.array([_b(json.loads((sup.OUT / "inlegalbert_description_v1_contested_frac25.json").read_text(encoding="utf-8"))["predictions"][i]) for i in np.array(ids)[K]]))
        b100 = bk.mcc(y[K], M["InLegalBERT (descriptions)"][K])
        res["S_D_bert_100_minus_25"] = {"diff": float(np.mean(b100 - b25)), "ci95": ci(b100 - b25)}
    for k1 in sc:
        for k2 in sc[k1]:
            sc[k1][k2].pop("_pred", None)
    res["S_D_data_scaling_fully_contested"] = sc

    # ---- S-E splits
    yr = np.array([meta[i].get("year") for i in ids], dtype=object)
    has = np.array([isinstance(x, (int, float)) and x == x or (isinstance(x, str) and x.isdigit()) for x in yr])
    years = np.array([int(x) if h else -1 for x, h in zip(yr, has)])
    ys = np.sort(years[has])
    cut = int(ys[int(np.argmin(np.abs(np.arange(1, len(ys) + 1) / len(ys) - 0.70)))])
    tr_ids = [ids[i] for i in range(len(ids)) if has[i] and years[i] <= cut]
    te_ids = [ids[i] for i in range(len(ids)) if has[i] and years[i] > cut]
    (OUT / "time_split.json").write_text(json.dumps({"cut_year": cut, "train_ids": tr_ids, "test_ids": te_ids}), encoding="utf-8")
    tfold = np.array([0 if (has[i] and years[i] <= cut) else (1 if has[i] else 0) for i in range(len(ids))])
    tmask = np.array([bool(has[i] and years[i] > cut) for i in range(len(ids))])
    res["S_E_time_split"] = {"cut_year": cut, "n_train": len(tr_ids), "n_test": len(te_ids), "test_years": sorted(set(int(x) for x in years[tmask])), "models": {}}
    tm = {"case type LR": lambda fo: sup.case_type_oof(con, fo), "TF-IDF class-balanced": lambda fo: bw.tfidf_cfg(con, t_con, fo, "L1"), "procedure-only LR": lambda fo: sup.procedure_only_oof(con, raw, fo)}
    for mname, fn in tm.items():
        pt = fn(tfold)
        pa = np.array([_b(pt[i]) for i in ids])
        sel = tmask
        d = {}
        for nm2, m2 in (("later-year contested rows", sel), ("later-year fully contested rows", sel & K)):
            cl = [courts[i] for i in np.where(m2)[0]]
            bt = Boot(cl)
            b_time, b_reg = bt.mcc(y[m2], pa[m2]), bt.mcc(y[m2], M[mname][m2])
            d[nm2] = {"n": int(m2.sum()), "time_split_mcc": mcc1(y[m2], pa[m2]), "time_split_ci95": ci(b_time), "registered_court_fold_mcc_same_rows": mcc1(y[m2], M[mname][m2]),
                      "difference_time_minus_court_folds": mcc1(y[m2], pa[m2]) - mcc1(y[m2], M[mname][m2]), "difference_ci95": ci(b_time - b_reg)}
        res["S_E_time_split"]["models"][mname] = d
    fb = sup.OUT / "inlegalbert_description_v1_contested_timesplit.json"
    if fb.exists():
        pt = json.loads(fb.read_text(encoding="utf-8"))["predictions"]
        pa = np.array([_b(pt[i]) if i in pt else False for i in ids])
        d = {}
        for nm2, m2 in (("later-year contested rows", tmask), ("later-year fully contested rows", tmask & K)):
            bt = Boot([courts[i] for i in np.where(m2)[0]])
            b_time, b_reg = bt.mcc(y[m2], pa[m2]), bt.mcc(y[m2], M["InLegalBERT (descriptions)"][m2])
            d[nm2] = {"n": int(m2.sum()), "time_split_mcc": mcc1(y[m2], pa[m2]), "time_split_ci95": ci(b_time), "registered_court_fold_mcc_same_rows": mcc1(y[m2], M["InLegalBERT (descriptions)"][m2]),
                      "difference_time_minus_court_folds": mcc1(y[m2], pa[m2]) - mcc1(y[m2], M["InLegalBERT (descriptions)"][m2]), "difference_ci95": ci(b_time - b_reg)}
        res["S_E_time_split"]["models"]["InLegalBERT (descriptions)"] = d
    else:
        res["S_E_time_split"]["models"]["InLegalBERT (descriptions)"] = "GPU run not finished"
    stt = np.array([meta[i]["state"] for i in ids])
    sfold = (stt == "Telangana").astype(int)
    res["S_E_state_transfer_exploratory"] = {}
    for mname, fn in tm.items():
        pt = fn(sfold)
        pa = np.array([_b(pt[i]) for i in ids])
        res["S_E_state_transfer_exploratory"][mname] = {}
        for s in ("Andhra Pradesh", "Telangana"):
            for nm2, m2 in ((f"{s}, contested", stt == s), (f"{s}, fully contested", (stt == s) & K)):
                bt = Boot([courts[i] for i in np.where(m2)[0]])
                res["S_E_state_transfer_exploratory"][mname][nm2] = {"n": int(m2.sum()), "trained_on_the_other_state_mcc": mcc1(y[m2], pa[m2]), "ci95": ci(bt.mcc(y[m2], pa[m2])),
                                                                     "registered_court_folds_mcc": mcc1(y[m2], M[mname][m2])}

    # ---- S-F abstention (fully contested rows)
    kidx = np.where(K)[0]
    conf_ch, conf_ct = np.abs(p - ch_thr)[kidx], np.abs(ct_score - 0.5)[kidx]
    res["S_F_abstention_fully_contested"] = selective(conf_ch, ch_pred[kidx], conf_ct, ref[kidx], y[kidx], [courts[i] for i in kidx], (1.0, 0.75, 0.5, 0.25))
    res["S_F_abstention_fully_contested"]["_note"] = "a = C+H2, b = case type; confidence = |p - fold threshold| for C+H2 and |score - 0.5| for case type; case type has few distinct scores, so ties are broken at random"
    # ---- S-G by case type
    cats = defaultdict(list)
    for i in kidx:
        cats[str(con[i].get("category"))].append(i)
    bt_ = {}
    for c, ix in sorted(cats.items(), key=lambda kv: -len(kv[1])):
        if len(ix) < 40:
            continue
        ix = np.array(ix)
        maj = bool(y[ix].mean() >= 0.5)
        bt_[c] = {"n": len(ix), "claimant_rate": float(y[ix].mean()), "acc_case_type": float((ref[ix] == y[ix]).mean()), "acc_case_majority": float(((y[ix] == maj)).mean()),
                  "acc_C+H2": float((ch_pred[ix] == y[ix]).mean()), "acc_InLegalBERT": float((M["InLegalBERT (descriptions)"][ix] == y[ix]).mean())}
    res["S_G_by_case_type_fully_contested"] = bt_
    (OUT / "stress.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("wrote", OUT / "stress.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
