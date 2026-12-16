"""L1 (leak meter) and L2 (outcome-word scan) of the 23 Nov 2026 plan. DEV ONLY, CPU only, no model call, no paid call, no test case, no answer key.
Defined after development results were seen. Prints counts, rates and metrics only: never case text.

L1  on the registered contested dev rows (decreed or dismissed under tag v1, fact-free filter on, with a v2 extract), the SAME five court-grouped folds as the other supervised rows:
      (a) case-type-only LR   (b) case-type LR + TF-IDF on the description   (c) case-type LR + TF-IDF on the v2 extract
    all trained on the training folds' contested rows only (class_weight balanced; TF-IDF fitted inside each training fold). Contested MCC with 95% court-cluster bootstrap CIs
    (4,000 replicates, seed 11) and the PAIRED differences b - a and c - a (one shared set of bootstrap weights).
L2  outcome-revealing words in the dev DESCRIPTIONS of contested cases: per word, the share of claimant-won and respondent-won descriptions that contain it; and the 20 words or
    two-word phrases (document frequency >= 20) whose rates differ most between the two groups.

Run (from backend/):  python -m scripts.paper1_leak_checks        # both
Output: data_cache/paper1/review_fixes/leak_meter.json, outcome_words.json, LEAK_CHECKS.md
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, ".")
DATA = Path(__file__).resolve().parent.parent / "data_cache"
OUT = DATA / "paper1" / "review_fixes"

PREDEFINED = [
    ("decreed", r"\bdecreed\b"), ("decree", r"\bdecree\b"), ("dismissed", r"\bdismissed\b"), ("ex parte", r"\bex[\s\-]?parte\b"), ("set ex parte", r"\bset\s+ex[\s\-]?parte\b"),
    ("failed to appear", r"\bfailed\s+to\s+appear\b"), ("did not appear", r"\bdid\s+not\s+appear\b"), ("absent", r"\babsent\b"), ("remained absent", r"\bremained\s+absent\b"),
    ("proved", r"\bproved\b"), ("not proved", r"\bnot\s+proved\b"), ("failed to prove", r"\bfailed\s+to\s+prove\b"), ("established", r"\bestablished\b"), ("allowed", r"\ballowed\b"),
    ("granted", r"\bgranted\b"), ("liable", r"\bliable\b"), ("entitled", r"\bentitled\b"), ("not entitled", r"\bnot\s+entitled\b"), ("in favour", r"\bin\s+favou?r\b"),
    ("ordered", r"\bordered\b"), ("directed to pay", r"\bdirected\s+to\s+pay\b"), ("costs", r"\bcosts?\b"), ("interest", r"\binterest\b"), ("compromise", r"\bcompromise\b"),
    ("withdrawn", r"\bwithdrawn?\b"), ("default", r"\bdefault\b"), ("rejected", r"\brejected\b"), ("hereby", r"\bhereby\b"), ("judgment", r"\bjudg(?:e)?ment\b"),
    ("court held", r"\bcourt\s+held\b"), ("concluded", r"\bconcluded\b"), ("found that", r"\bfound\s+that\b"),
]


def l1(exclude: set | None = None) -> dict:
    import scripts.paper1_review_fixes as rf
    from scripts.paper1_bundle_posthoc import Boot, ci, mcc1

    v, ctx = rf.load_view("v1")
    folds = np.array(rf.sup.fold_ids(v))
    ext = {r["case_id"]: r for r in (json.loads(x) for x in (DATA / "paper1" / "extractive_v2" / "extractive_inputs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    idx = [i for i, r in enumerate(v) if r["ending"] in rf.an.CONTESTED and (ext.get(r["case_id"]) or {}).get("text") and r["case_id"] not in (exclude or set())]
    rows = [v[i] for i in idx]
    fo = folds[idx]
    y = np.array([r["y"] for r in rows], bool)
    cats = sorted({(r.get("category") or "?") for r in rows})
    X_cat = csr_matrix(np.array([[1.0 if (r.get("category") or "?") == c else 0.0 for c in cats] for r in rows]))
    d_txt = [ctx["desc"][r["case_id"]] for r in rows]
    x_txt = [ext[r["case_id"]]["text"] for r in rows]

    def oof(texts):
        pred = np.zeros(len(rows), bool)
        for f in sorted(set(fo)):
            tr, te = np.where(fo != f)[0], np.where(fo == f)[0]
            if texts is None:
                Xtr, Xte = X_cat[tr], X_cat[te]
            else:
                tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True, lowercase=True, stop_words="english")
                Ttr = tf.fit_transform([texts[i] for i in tr])
                Tte = tf.transform([texts[i] for i in te])
                Xtr, Xte = hstack([X_cat[tr], Ttr]).tocsr(), hstack([X_cat[te], Tte]).tocsr()
            m = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0, solver="liblinear").fit(Xtr, y[tr])
            pred[te] = m.predict(Xte).astype(bool)
        return pred

    P = {"a_case_type_only": oof(None), "b_case_type_plus_tfidf_description": oof(d_txt), "c_case_type_plus_tfidf_v2_extract": oof(x_txt), "d_tfidf_description_only": None}
    # (d) description TF-IDF alone, for context
    pred_d = np.zeros(len(rows), bool)
    for f in sorted(set(fo)):
        tr, te = np.where(fo != f)[0], np.where(fo == f)[0]
        tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True, stop_words="english")
        m = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0, solver="liblinear").fit(tf.fit_transform([d_txt[i] for i in tr]), y[tr])
        pred_d[te] = m.predict(tf.transform([d_txt[i] for i in te])).astype(bool)
    P["d_tfidf_description_only"] = pred_d
    bt = Boot([r["court"] for r in rows])
    boot = {k: bt.mcc(y, p) for k, p in P.items()}
    res = {"n_contested": len(rows), "claimant_rate": float(y.mean()), "folds": "registered five court-grouped folds (scripts.paper1_supervised.fold_ids)", "reps": 4000, "seed": 11, "rows": {}}
    for k, p in P.items():
        res["rows"][k] = {"mcc": mcc1(y, p), "mcc_ci95": ci(boot[k]), "accuracy": float((p == y).mean()), "predicted_claimant_share": float(p.mean())}
    for lab, k in (("b_minus_a", "b_case_type_plus_tfidf_description"), ("c_minus_a", "c_case_type_plus_tfidf_v2_extract")):
        d = boot[k] - boot["a_case_type_only"]
        res[lab] = {"difference": res["rows"][k]["mcc"] - res["rows"]["a_case_type_only"]["mcc"], "ci95": ci(d), "ci_excludes_zero": bool(ci(d)[0] > 0 or ci(d)[1] < 0)}
    res["reference_leaky_v1_extract_mcc_earlier_work"] = 0.70
    return res


def l2() -> dict:
    import scripts.paper1_district_dev as dd

    cases = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    man = json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))
    assert not ({c["case_id"] for c in cases} & set(man["test_ids"]))
    con = [c for c in cases if (c.get("source") or {}).get("disposal") in ("decreed", "dismissed") and (c.get("case_description") or "").strip()]
    win = np.array([(c["source"]["disposal"] == "decreed") for c in con], bool)
    docs = [c["case_description"] for c in con]
    nC, nR = int(win.sum()), int((~win).sum())
    res = {"n_contested_descriptions": len(con), "claimant_won": nC, "respondent_won": nR, "words": [], "top20_most_different": []}
    for name, rx in PREDEFINED:
        r = re.compile(rx, re.I)
        has = np.array([bool(r.search(d)) for d in docs])
        kc, kr = int(has[win].sum()), int(has[~win].sum())
        res["words"].append({"term": name, "claimant_won_count": kc, "claimant_won_rate": kc / nC, "respondent_won_count": kr, "respondent_won_rate": kr / nR, "difference_pp": 100 * (kc / nC - kr / nR)})
    cv = CountVectorizer(binary=True, ngram_range=(1, 2), min_df=20, stop_words="english", token_pattern=r"(?u)\b[a-z][a-z]+\b", lowercase=True)
    M = cv.fit_transform(docs).tocsc()
    names = cv.get_feature_names_out()
    kc = np.asarray(M[win].sum(axis=0)).ravel()
    kr = np.asarray(M[~win].sum(axis=0)).ravel()
    diff = kc / nC - kr / nR
    for j in np.argsort(-np.abs(diff))[:20]:
        res["top20_most_different"].append({"term": str(names[j]), "claimant_won_count": int(kc[j]), "claimant_won_rate": float(kc[j] / nC), "respondent_won_count": int(kr[j]), "respondent_won_rate": float(kr[j] / nR), "difference_pp": float(100 * diff[j])})
    res["vocabulary_size_df_ge_20"] = int(len(names))
    return res


def main() -> int:
    r1, r2 = l1(), l2()
    (OUT / "leak_meter.json").write_text(json.dumps(r1, indent=1), encoding="utf-8")
    (OUT / "outcome_words.json").write_text(json.dumps(r2, indent=1), encoding="utf-8")
    L = ["# Do the descriptions leak? L1 and L2 (DEV only; CPU; no case text printed)", "", f"## L1 leak meter: {r1['n_contested']:,} contested dev rows (claimant won {100 * r1['claimant_rate']:.1f}%), five court-grouped folds, 4,000 court-cluster bootstrap replicates", "",
         "| model | contested MCC (95% CI) | accuracy | predicted claimant share |", "|---|---|---|---|"]
    for k, d in r1["rows"].items():
        L.append(f"| {k} | {d['mcc']:+.3f} ({d['mcc_ci95'][0]:+.3f} to {d['mcc_ci95'][1]:+.3f}) | {100 * d['accuracy']:.1f}% | {100 * d['predicted_claimant_share']:.0f}% |")
    for lab in ("b_minus_a", "c_minus_a"):
        d = r1[lab]
        L.append(f"\n* paired {lab.replace('_', ' ')}: {d['difference']:+.3f} (95% CI {d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}); interval excludes zero: {d['ci_excludes_zero']}")
    L += ["", f"Reference: the leaky v1 extract scored about +{r1['reference_leaky_v1_extract_mcc_earlier_work']:.2f} in the earlier work.", "",
          f"## L2 outcome words in {r2['n_contested_descriptions']:,} contested dev descriptions (claimant won {r2['claimant_won']:,}; respondent won {r2['respondent_won']:,})", "",
          "| term | claimant-won descriptions containing it | respondent-won descriptions containing it | difference (points) |", "|---|---|---|---|"]
    for w in sorted(r2["words"], key=lambda d: -abs(d["difference_pp"])):
        L.append(f"| {w['term']} | {w['claimant_won_count']:,} ({100 * w['claimant_won_rate']:.1f}%) | {w['respondent_won_count']:,} ({100 * w['respondent_won_rate']:.1f}%) | {w['difference_pp']:+.1f} |")
    L += ["", "### The 20 words or two-word phrases whose rates differ most (document frequency at least 20)", "", "| term | claimant-won | respondent-won | difference (points) |", "|---|---|---|---|"]
    for w in r2["top20_most_different"]:
        L.append(f"| {w['term']} | {w['claimant_won_count']:,} ({100 * w['claimant_won_rate']:.1f}%) | {w['respondent_won_count']:,} ({100 * w['respondent_won_rate']:.1f}%) | {w['difference_pp']:+.1f} |")
    (OUT / "LEAK_CHECKS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
