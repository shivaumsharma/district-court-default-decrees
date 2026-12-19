"""R16 (docs/paper/PREREGISTRATION.md, 27 Nov 2026): prompts vs trained text models on the non-debt rows, by AUROC. CPU only; no model call; no test id.

  python -X utf8 -m scripts.paper_v3_auroc2     (from backend/)    Output: data_cache/paper1/review_fixes/paper_v3_auroc2.json, docs/paper/PAPER_V3_AUROC2.md
Dev: out-of-fold probabilities of TF-IDF (extract), TF-IDF (description), metadata + length on the registered court folds; H1: TF-IDF (extract) fitted on dev contested rows. InLegalBERT: binary predictions only (AUROC = balanced accuracy).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import scripts.fewshot_run as fr  # noqa: E402
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper1_district_dev as dd  # noqa: E402
import scripts.paper1_review_fixes as rf  # noqa: E402
from scripts.paper1_bundle_posthoc import ci  # noqa: E402

REPS = 10000
ROOT = Path(__file__).resolve().parents[2]
DEBT = "small_claims_debt_recovery"


def aur(y, s):
    return float(d6.auc_weighted(y, s, np.ones(len(y))))


def oof_proba(n, folds, y, w, fit_predict):
    out = np.full(n, np.nan)
    for k in sorted(set(folds)):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        out[te] = fit_predict(tr, te)
    return out


def main() -> int:
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    sup, an = rf.sup, rf.an
    v, ctx = rf.load_view("v1")
    folds, desc, meta = np.array(ctx["folds"]), ctx["desc"], ctx["meta"]
    idx = [i for i, r in enumerate(v) if r["ending"] in an.CONTESTED]
    con = [v[i] for i in idx]
    fcon = folds[idx]
    ids = [r["case_id"] for r in con]
    n = len(con)
    y = np.array([bool(r["y"]) for r in con])
    w = np.array([r["w"] for r in con], dtype=float)
    courts = np.array([r["court"] for r in con], dtype=object)
    ext = sup.v2_extract_map()
    t_ext = [ext.get(i, "") for i in ids]
    t_desc = [desc[i] for i in ids]

    def tfidf(texts, **kw):
        def fp(tr, te):
            vec = TfidfVectorizer(**kw)
            m = LogisticRegression(C=1.0, max_iter=2000).fit(vec.fit_transform([texts[i] for i in tr]), y[tr], sample_weight=w[tr])
            return m.predict_proba(vec.transform([texts[i] for i in te]))[:, 1]
        return oof_proba(n, fcon, y, w, fp)

    p_tf_ext = tfidf(t_ext, ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True, stop_words="english")
    p_tf_desc = tfidf(t_desc, ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    cat = np.array([[str(r.get("court")), str(r.get("category")), str((meta.get(r["case_id"]) or {}).get("state"))] for r in con], dtype=object)
    num = np.array([[float((meta.get(r["case_id"]) or {}).get("year") or 0), math.log1p(len(desc.get(r["case_id"]) or ""))] for r in con])

    def fp_meta(tr, te):
        enc, sc = OneHotEncoder(handle_unknown="ignore").fit(cat[tr]), StandardScaler().fit(num[tr])
        X = lambda ix: hstack([enc.transform(cat[ix]), csr_matrix(sc.transform(num[ix]))]).tocsr()  # noqa: E731
        return LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(X(tr), y[tr], sample_weight=w[tr]).predict_proba(X(te))[:, 1]
    p_meta = oof_proba(n, fcon, y, w, fp_meta)

    def binary(fname):
        d = json.loads((sup.OUT / fname).read_text(encoding="utf-8"))["predictions"]
        return np.array([float(bool(d[i]["claimant_prevailed_ai"] if isinstance(d.get(i), dict) else d.get(i))) if i in d else np.nan for i in ids])
    b_ext = binary("inlegalbert_extract_v1_contested.json")
    b_desc = binary("inlegalbert_description_v1_contested.json")

    ct = np.array(d6.casetype_scores(con, fcon, category_source="pre_decision"))
    pc = sup.pre_decision_categories(con, fcon)
    fcj = json.loads((rf.OUT / "fully_contested.json").read_text(encoding="utf-8"))["cases"]
    K = np.array([bool(fcj[i]["kept"]) for i in ids])
    nd = K & np.array([pc[i] != DEBT for i in ids])
    ck = dd.Checkpoint(fr.CK)
    fs = np.array([ck.get(fr.SYSTEM, i)["claimant_win_probability"] if isinstance(ck.get(fr.SYSTEM, i), dict) else np.nan for i in ids])
    zp = d6.load_probs()
    zs = np.array([zp[i]["claimant_win_probability"] if i in zp else np.nan for i in ids])
    scores = {"frozen_prompt": zs, "four_shot": fs, "case_type": ct, "tfidf_extract": p_tf_ext, "tfidf_description": p_tf_desc, "metadata_length": p_meta, "inlegalbert_extract_binary": b_ext, "inlegalbert_description_binary": b_desc}
    m = nd.copy()
    for s in scores.values():
        m &= ~np.isnan(s)
    res = {"dev": {"n": int(m.sum()), "clusters": len(set(courts[m])), "auroc": {}, "prompt_minus_model": {}}, "h1": {}}
    boots = {k: d6.boot_auc(y[m], s[m], list(courts[m]), reps=REPS) for k, s in scores.items()}
    for k, s in scores.items():
        res["dev"]["auroc"][k] = {"auroc": aur(y[m], s[m]), "ci95": ci(boots[k])}
    for pr in ("frozen_prompt", "four_shot"):
        res["dev"]["prompt_minus_model"][pr] = {k: {"diff": aur(y[m], scores[pr][m]) - aur(y[m], scores[k][m]), "ci95": ci(boots[pr] - boots[k])} for k in scores if k not in ("frozen_prompt", "four_shot")}

    # ---- H1: TF-IDF on extracts fitted on dev contested rows (E1 settings); InLegalBERT binary
    hs, L, newx, pcat, rows = fr._h1_rows()
    ckh = dd.Checkpoint(fr.CK_H1)
    ckz = dd.Checkpoint(hs.DATA / "paper1" / "heldout_apts" / "chh2_checkpoint.jsonl")
    ans = [d for d in rows if isinstance(ckh.get(fr.SYSTEM, d["case_id"]), dict) and isinstance(ckz.get("C", d["case_id"]), dict) and ckz.get("C", d["case_id"]).get("claimant_win_probability") is not None]
    have = np.array([bool(ext.get(i)) for i in ids])
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True, stop_words="english")
    lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", solver="liblinear").fit(vec.fit_transform([t_ext[i] for i in np.where(have)[0]]), y[have])
    h = {"y": np.array([d["y"] for d in ans], bool), "courts": [d["complex"] for d in ans]}
    enc, ctm, _t, _ = hs.dev_fits()
    bp = json.loads((hs.DATA / "paper1" / "heldout_apts" / "bert_preds.json").read_text(encoding="utf-8"))["predictions"]
    hs_scores = {"frozen_prompt": np.array([ckz.get("C", d["case_id"])["claimant_win_probability"] for d in ans]), "four_shot": np.array([ckh.get(fr.SYSTEM, d["case_id"])["claimant_win_probability"] for d in ans]),
                 "case_type": ctm.predict_proba(enc.transform(np.array([[str(pcat[d["case_id"]])] for d in ans])))[:, 1],
                 "tfidf_extract": lr.predict_proba(vec.transform([newx[d["case_id"]] for d in ans]))[:, 1],
                 "inlegalbert_extract_binary": np.array([float(bool(bp[d["case_id"]])) if d["case_id"] in bp else np.nan for d in ans])}
    mh = np.ones(len(ans), bool)
    for s in hs_scores.values():
        mh &= ~np.isnan(s)
    hb = {k: d6.boot_auc(h["y"][mh], s[mh], [c for c, o in zip(h["courts"], mh) if o], reps=REPS) for k, s in hs_scores.items()}
    res["h1"] = {"n": int(mh.sum()), "clusters": len({c for c, o in zip(h["courts"], mh) if o}), "auroc": {k: {"auroc": aur(h["y"][mh], s[mh]), "ci95": ci(hb[k])} for k, s in hs_scores.items()}, "prompt_minus_model": {}}
    for pr in ("frozen_prompt", "four_shot"):
        res["h1"]["prompt_minus_model"][pr] = {k: {"diff": aur(h["y"][mh], hs_scores[pr][mh]) - aur(h["y"][mh], hs_scores[k][mh]), "ci95": ci(hb[pr] - hb[k])} for k in hs_scores if k not in ("frozen_prompt", "four_shot")}
    (rf.OUT / "paper_v3_auroc2.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    out = ["# R16: prompts vs trained text models on the non-debt rows (AUROC; paired court-cluster bootstrap)", ""]
    for part, d in (("Dev non-debt fully contested", res["dev"]), ("H1 non-debt answered", res["h1"])):
        out.append(f"**{part}** (n {d['n']}, {d['clusters']} courts): " + "; ".join(f"{k} {f3(v['auroc'])} ({f3(v['ci95'][0])} to {f3(v['ci95'][1])})" for k, v in d["auroc"].items()) + ".")
        for pr, dd_ in d["prompt_minus_model"].items():
            out.append(f"  {pr} minus: " + "; ".join(f"{k} {x['diff']:+.3f} ({x['ci95'][0]:+.3f} to {x['ci95'][1]:+.3f})" for k, x in dd_.items()) + ".")
        out.append("")
    (ROOT / "docs" / "paper" / "PAPER_V3_AUROC2.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
