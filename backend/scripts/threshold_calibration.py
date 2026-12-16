"""T1 (docs/paper/PREREGISTRATION.md, entry 'T1', 1 Dec 2026): threshold-matched comparison, calibration and agreement. CPU only; no model call; nothing rescored.

  python -X utf8 -m scripts.threshold_calibration

Thresholds for TF-IDF (extract) and case type are tuned on DEV fully contested out-of-fold probabilities by the same rule as the frozen prompt's (grid 0.05-0.95 step 0.01, maximise MCC);
the prompt keeps its registered threshold. Scoring on the stored H1 and H2 predictions (fully contested, answered rows).
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, ".")
import scripts.h2_run_score as h2  # noqa: E402
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper1_district_dev as dd  # noqa: E402
import scripts.paper1_review_fixes as rf  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402
from scripts.paper_v3_analyses import diff_stats  # noqa: E402

DEBT = h2.DEBT
REPS = 10000
GRID = np.arange(0.05, 0.951, 0.01)


def tune(y, p):
    best, thr = -2.0, 0.5
    for t in GRID:
        m = mcc1(y, p > t)
        if m > best + 1e-12:
            best, thr = m, float(t)
    return thr, best


def dev_oof():
    """Out-of-fold dev probabilities (contested rows): TF-IDF on extracts and case type (pre-decision category), plus the stored frozen-prompt probability."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder

    sup, an = rf.sup, rf.an
    v, ctx = rf.load_view("v1")
    folds = np.array(ctx["folds"])
    idx = [i for i, r in enumerate(v) if r["ending"] in an.CONTESTED]
    con = [v[i] for i in idx]
    fcon = folds[idx]
    ids = [r["case_id"] for r in con]
    y = np.array([bool(r["y"]) for r in con])
    w = np.array([r["w"] for r in con], dtype=float)
    fcj = json.loads((d6.OUT / "fully_contested.json").read_text(encoding="utf-8"))["cases"]
    K = np.array([bool(fcj[i]["kept"]) for i in ids])
    assert K.sum() == 1861 and len(con) == 3563
    ext = sup.v2_extract_map()
    llm_cats = np.array([[str(r.get("category"))] for r in con])
    pc = sup.pre_decision_categories(con, fcon)
    pre_cats = np.array([[pc[i]] for i in ids])
    tf, ct = np.full(len(con), np.nan), np.full(len(con), np.nan)
    for k in sorted(set(fcon)):
        tr, te = np.where(fcon != k)[0], np.where(fcon == k)[0]
        trx = [i for i in tr if ids[i] in ext]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True, stop_words="english")
        lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", solver="liblinear").fit(vec.fit_transform([ext[ids[i]] for i in trx]), y[trx])
        tex = [i for i in te if ids[i] in ext]
        if tex:
            tf[tex] = lr.predict_proba(vec.transform([ext[ids[i]] for i in tex]))[:, 1]
        enc = OneHotEncoder(handle_unknown="ignore").fit(llm_cats[tr])
        m = LogisticRegression(class_weight="balanced", C=1.0, solver="liblinear").fit(enc.transform(llm_cats[tr]), y[tr], sample_weight=w[tr])
        ct[te] = m.predict_proba(enc.transform(pre_cats[te]))[:, 1]
    probs = d6.load_probs()
    z = np.array([probs[i]["claimant_win_probability"] if i in probs else np.nan for i in ids])
    return {"y": y, "K": K, "tf": tf, "ct": ct, "z": z}


def cluster_mean_boot(bt: Boot, e: np.ndarray) -> np.ndarray:
    k = len(bt.ucl)
    return (bt.W @ np.bincount(bt.cl, weights=e, minlength=k)) / (bt.W @ np.bincount(bt.cl, minlength=k))


def main() -> int:
    from sklearn.linear_model import LogisticRegression

    hs, _L2, newx2, pcat2, rows2 = h2.rows_for(h2.DIR2, False)
    _hs, _L1, newx1, pcat1, rows1 = h2.rows_for(h2.DIR1, False)
    enc, ctm, thr_prompt, _ = hs.dev_fits()
    dev = dev_oof()
    K = dev["K"]
    yK = dev["y"][K]
    thr = {"tf": tune(yK[~np.isnan(dev["tf"][K])], dev["tf"][K][~np.isnan(dev["tf"][K])]), "ct": tune(yK, dev["ct"][K])}
    ok = K & ~np.isnan(dev["z"])
    # recalibration of the prompt probability on dev (1-d logistic regression)
    plat = LogisticRegression(C=1e6, solver="lbfgs").fit(dev["z"][ok].reshape(-1, 1), dev["y"][ok])
    res = {"thresholds": {"prompt (registered, dev-tuned)": thr_prompt, "tfidf": thr["tf"][0], "case_type": thr["ct"][0]},
           "dev_oof_mcc_at_tuned_threshold": {"tfidf": thr["tf"][1], "case_type": thr["ct"][1]},
           "dev_oof_mcc_at_0.5": {"tfidf": mcc1(yK, dev["tf"][K] > 0.5), "case_type": mcc1(yK, dev["ct"][K] > 0.5)}}
    # held-out rows: same construction as the H2 extension
    from sklearn.feature_extraction.text import TfidfVectorizer

    sup, an = rf.sup, rf.an
    v, _ctx = rf.load_view("v1")
    con = [r for r in v if r["ending"] in an.CONTESTED]
    ext = sup.v2_extract_map()
    have = [r for r in con if ext.get(r["case_id"])]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True, stop_words="english")
    lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", solver="liblinear").fit(vec.fit_transform([ext[r["case_id"]] for r in have]), np.array([bool(r["y"]) for r in have]))
    allx = {**newx1, **newx2}
    cks = {"H1": dd.Checkpoint(h2.OUT1 / "chh2_checkpoint.jsonl"), "H2": dd.Checkpoint(h2.OUT2 / "chh2_checkpoint.jsonl")}
    R = []
    for tag, rr, pc_ in (("H1", rows1, pcat1), ("H2", rows2, pcat2)):
        for d in rr:
            z = cks[tag].get("C", d["case_id"])
            if not (isinstance(z, dict) and z.get("claimant_win_probability") is not None):
                continue
            cat = str(pc_[d["case_id"]])
            X = enc.transform(np.array([[cat]]))
            R.append({"set": tag, "y": bool(d["y"]), "court": d["complex"], "cat": cat, "z": float(z["claimant_win_probability"]), "ct": float(ctm.predict_proba(X)[:, 1][0]), "tf": float(lr.predict_proba(vec.transform([allx[d["case_id"]]]))[:, 1][0])})
    assert len(R) == 629 + 1337, len(R)

    def block(rows):
        y = np.array([r["y"] for r in rows]); courts = [r["court"] for r in rows]
        z, ct, tf = (np.array([r[k] for r in rows]) for k in ("z", "ct", "tf"))
        zr = plat.predict_proba(z.reshape(-1, 1))[:, 1]
        bt = Boot(courts, reps=REPS)
        pred = {"prompt": z > thr_prompt, "case_type": ct > thr["ct"][0], "tfidf": tf > thr["tf"][0]}
        pred_default = {"case_type_at_0.5": ct > 0.5, "tfidf_at_0.5": tf > 0.5}
        bm = {k: bt.mcc(y, p) for k, p in pred.items()}
        out = {"n": len(rows), "clusters": len(set(courts)), "claimant_rate": float(y.mean()), "mcc": {k: mcc1(y, p) for k, p in pred.items()}, "mcc_default_threshold": {k: mcc1(y, p) for k, p in pred_default.items()},
               "mcc_ci95": {k: ci(b) for k, b in bm.items()}, "predicted_claimant_share": {k: float(p.mean()) for k, p in pred.items()}}
        for a, b in (("prompt", "case_type"), ("tfidf", "case_type"), ("tfidf", "prompt")):
            s = diff_stats(bm[a] - bm[b], mcc1(y, pred[a]) - mcc1(y, pred[b]))
            out[f"{a}_minus_{b}"] = {k: s[k] for k in ("diff", "ci95", "upper_one_sided_95", "p_two_sided")}
        # calibration
        eps = 1e-6
        def brier(p): return (p - y) ** 2
        def logloss(p): pp = np.clip(p, eps, 1 - eps); return -(y * np.log(pp) + (~y) * np.log(1 - pp))
        base = np.full(len(y), float(dev["y"][K].mean()))
        probs = {"prompt_raw": z, "prompt_recalibrated_on_dev": zr, "case_type": ct, "tfidf": tf, "dev_base_rate": base}
        out["brier"] = {k: {"value": float(brier(p).mean()), "ci95": ci(cluster_mean_boot(bt, brier(p)))} for k, p in probs.items()}
        out["log_loss"] = {k: {"value": float(logloss(p).mean()), "ci95": ci(cluster_mean_boot(bt, logloss(p)))} for k, p in probs.items()}
        out["brier_difference_vs_case_type"] = {k: {"diff": float(brier(p).mean() - brier(ct).mean()), "ci95": ci(cluster_mean_boot(bt, brier(p)) - cluster_mean_boot(bt, brier(ct)))} for k, p in probs.items() if k not in ("case_type",)}
        out["brier_difference_vs_dev_base_rate"] = {k: {"diff": float(brier(p).mean() - brier(base).mean()), "ci95": ci(cluster_mean_boot(bt, brier(p)) - cluster_mean_boot(bt, brier(base)))} for k, p in probs.items() if k != "dev_base_rate"}
        # agreement
        ctb5 = ct > 0.5
        out["agreement"] = {"prompt_equals_case_type (tuned thresholds)": float(np.mean(pred["prompt"] == pred["case_type"])), "prompt_equals_case_type (case type at 0.5)": float(np.mean(pred["prompt"] == ctb5)),
                            "prompt_equals_tfidf": float(np.mean(pred["prompt"] == pred["tfidf"])), "tfidf_equals_case_type": float(np.mean(pred["tfidf"] == pred["case_type"])),
                            "share_of_prompt_claimant_answers_where_case_type_also_claimant": float(np.mean(pred["case_type"][pred["prompt"]])) if pred["prompt"].any() else None,
                            "case_type_claimant_share": float(pred["case_type"].mean()), "prompt_claimant_share": float(pred["prompt"].mean())}
        return out

    res["H1+H2"] = block(R)
    res["H1"] = block([r for r in R if r["set"] == "H1"])
    res["H2"] = block([r for r in R if r["set"] == "H2"])
    res["H1+H2 non-debt"] = block([r for r in R if r["cat"] != DEBT])
    reading = res["H1+H2"]["tfidf_minus_case_type"]["ci95"]
    res["reading"] = {"rule": "TF-IDF does not beat case type at matched thresholds iff the pooled interval includes zero", "tfidf_minus_case_type_ci95": reading, "tfidf_beats_case_type": bool(reading[0] > 0)}
    (rf.OUT / "t1_threshold_calibration.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")

    f3 = lambda x: f"{x:+.3f}"  # noqa: E731
    L = ["# T1: threshold-matched comparison, calibration, agreement (entry T1; CPU only; stored predictions)", "",
         f"Thresholds (maximise MCC on dev fully contested out-of-fold probabilities, grid 0.05-0.95): prompt {thr_prompt:.2f} (registered), TF-IDF {thr['tf'][0]:.2f} (dev OOF MCC {thr['tf'][1]:+.3f}; at 0.5 {res['dev_oof_mcc_at_0.5']['tfidf']:+.3f}), case type {thr['ct'][0]:.2f} (dev OOF MCC {thr['ct'][1]:+.3f}; at 0.5 {res['dev_oof_mcc_at_0.5']['case_type']:+.3f}).", ""]
    for name in ("H1+H2", "H1", "H2", "H1+H2 non-debt"):
        d = res[name]
        L += [f"## {name} (n {d['n']}, {d['clusters']} courts, claimant rate {100 * d['claimant_rate']:.1f}%)", "",
              "* MCC at matched thresholds: " + "; ".join(f"{k} {f3(v)} ({f3(d['mcc_ci95'][k][0])} to {f3(d['mcc_ci95'][k][1])})" for k, v in d["mcc"].items()) + "; at default 0.5: " + "; ".join(f"{k} {f3(v)}" for k, v in d["mcc_default_threshold"].items()) + ".",
              "* Differences: " + "; ".join(f"{k.replace('_', ' ')} {f3(d[k]['diff'])} ({f3(d[k]['ci95'][0])} to {f3(d[k]['ci95'][1])}, upper {f3(d[k]['upper_one_sided_95'])})" for k in ("prompt_minus_case_type", "tfidf_minus_case_type", "tfidf_minus_prompt")) + ".",
              "* Predicted-claimant share: " + "; ".join(f"{k} {100 * v:.1f}%" for k, v in d["predicted_claimant_share"].items()) + ".",
              "* Brier: " + "; ".join(f"{k} {v['value']:.4f} ({v['ci95'][0]:.4f} to {v['ci95'][1]:.4f})" for k, v in d["brier"].items()) + ".",
              "* Brier minus case type: " + "; ".join(f"{k} {x['diff']:+.4f} ({x['ci95'][0]:+.4f} to {x['ci95'][1]:+.4f})" for k, x in d["brier_difference_vs_case_type"].items()) + ".",
              "* Brier minus constant dev base rate: " + "; ".join(f"{k} {x['diff']:+.4f} ({x['ci95'][0]:+.4f} to {x['ci95'][1]:+.4f})" for k, x in d["brier_difference_vs_dev_base_rate"].items()) + ".",
              "* Log loss: " + "; ".join(f"{k} {v['value']:.3f}" for k, v in d["log_loss"].items()) + ".",
              "* Agreement: " + "; ".join(f"{k} {100 * v:.1f}%" if v is not None else f"{k} n/a" for k, v in d["agreement"].items()) + ".", ""]
    L += [f"**Registered reading rule:** TF-IDF minus case type at matched thresholds (pooled) {f3(reading[0])} to {f3(reading[1])} -> " + ("TF-IDF BEATS case type at matched thresholds." if reading[0] > 0 else "interval includes zero or lies below it: the fixed-threshold null for TF-IDF stands.")]
    (h2.ROOT / "docs" / "paper" / "T1_RESULT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
