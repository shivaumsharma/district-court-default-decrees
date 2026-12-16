"""R1 of the 23 Nov 2026 follow-up: every supervised row of the dev table recomputed TWO ways, with the SAME five registered court-grouped folds (scripts.paper1_supervised.fold_ids over
the registered winner-task rows; the contested-only runs use those same fold labels restricted to the contested rows). DEV ONLY, CPU only, no model call, no test case.

  setup ALL        trained on every registered winner-task row (3,563 contested + 2,098 ex parte rows; ex parte rows carry the registered inverse-probability weights), as Table II
  setup CONTESTED  trained on the training folds' contested rows only
Both are scored on the contested rows only (contested MCC with the court-cluster bootstrap, 4,000 replicates, seed 11, the registered scoring code).
TF-IDF is also decomposed: {trained on all, trained on contested} x {Table II vectorizer settings, L1 vectorizer settings}.
InLegalBERT rows are NOT recomputed (fine-tuning five folds twice needs a GPU); their stored all-cases-trained results are listed for reference.

Run (from backend/):  python -m scripts.paper1_supervised_both_ways
Output: data_cache/paper1/review_fixes/supervised_both_ways.json and SUPERVISED_BOTH_WAYS.md
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, ".")
import scripts.paper1_review_fixes as rf  # noqa: E402

sup, an = rf.sup, rf.an
OUT = rf.OUT


def tfidf_cfg(rows, texts, folds, cfg: str) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    def fp(tr, te, y, w):
        if cfg == "tableII":
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
            m = LogisticRegression(C=1.0, max_iter=2000)
        else:   # "L1"
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True, stop_words="english")
            m = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", solver="liblinear")
        X = vec.fit_transform([texts[i] for i in tr])
        return m.fit(X, y[tr], sample_weight=w[tr]).predict(vec.transform([texts[i] for i in te]))
    return sup._oof(rows, folds, fp)


def main() -> int:
    v, ctx = rf.load_view("v1")
    folds, desc, meta, raw = np.array(ctx["folds"]), ctx["desc"], ctx["meta"], ctx["raw"]
    idx = [i for i, r in enumerate(v) if r["ending"] in an.CONTESTED]
    con = [v[i] for i in idx]
    fcon = folds[idx]
    t_all = [desc[r["case_id"]] for r in v]
    t_con = [desc[r["case_id"]] for r in con]

    models = {
        "case_type_lr": (lambda rows, fo, tx: sup.case_type_oof(rows, fo, contested_only=False), "Case-type LR (Table II, earlier all-rows training; the canonical contested-only version is the second column)"),
        "tfidf_lr": (lambda rows, fo, tx: sup.tfidf_oof(rows, tx, fo), "TF-IDF + LR on descriptions (Table II)"),
        "procedure_only": (lambda rows, fo, tx: sup.procedure_only_oof(rows, raw, fo), "Procedure-only LR (Table II)"),
        "metadata_length": (lambda rows, fo, tx: sup.metadata_length_oof(rows, meta, desc, fo), "Metadata + length LR (Table II)"),
        "case_type_majority": (lambda rows, fo, tx: rf.case_type_majority_oof(rows, fo), "Case-type majority (22 Nov baseline)"),
        "text_case_type_lr": (lambda rows, fo, tx: rf.text_case_type_oof(rows, tx, fo), "TF-IDF + case type LR (22 Nov baseline)"),
        "metadata_text_lr": (lambda rows, fo, tx: rf.metadata_text_oof(rows, tx, meta, fo, with_length=False), "Metadata + TF-IDF LR (22 Nov baseline)"),
        "metadata_no_length": (lambda rows, fo, tx: rf.metadata_variant_oof(rows, meta, tx, fo, use_length=False), "Metadata without length LR (22 Nov baseline)"),
        "tfidf_tableII_settings": (lambda rows, fo, tx: tfidf_cfg(rows, tx, fo, "tableII"), "TF-IDF, Table II settings (decomposition)"),
        "tfidf_L1_settings": (lambda rows, fo, tx: tfidf_cfg(rows, tx, fo, "L1"), "TF-IDF, L1 settings (decomposition)"),
    }
    res = {"note": "DEV ONLY; defined after development results were seen; same registered court-grouped folds; scored on the 3,563 contested rows", "n_contested": len(con), "n_all_rows": len(v),
           "claimant_rate_contested": float(np.mean([r["y"] for r in con])), "claimant_rate_all_rows_unweighted": float(np.mean([r["y"] for r in v])),
           "claimant_rate_all_rows_weighted": float(sum(r["w"] for r in v if r["y"]) / sum(r["w"] for r in v)), "rows": {}}
    for key, (fn, label) in models.items():
        pa = fn(v, folds, t_all)                       # trained on ALL winner-task rows
        pc = fn(con, fcon, t_con)                      # trained on CONTESTED rows only
        out = {"label": label}
        for tag, preds in (("trained_on_all_rows", pa), ("trained_on_contested_only", pc)):
            for r in con:
                r["preds"][f"{key}__{tag}"] = preds[r["case_id"]]
            m = rf.group_metrics(con, f"{key}__{tag}", rf.pred_of, reps=rf.REPS)
            ans = [an.answer(preds[r["case_id"]]) for r in con]
            ans = [a for a in ans if a is not None]
            out[tag] = {"mcc": m.get("mcc"), "mcc_ci95": m.get("mcc_ci95"), "accuracy": m.get("accuracy"), "balanced_accuracy": m.get("balanced_accuracy"), "coverage": m.get("coverage"),
                        "predicted_claimant_share": float(np.mean(ans)) if ans else None}
        res["rows"][key] = out
        print(f"{label}: all {out['trained_on_all_rows']['mcc']:+.3f} | contested-only {out['trained_on_contested_only']['mcc']:+.3f}", flush=True)
    # InLegalBERT: stored, all-cases trained
    for k in ("inlegalbert_description", "inlegalbert_extract"):
        if k in v[0]["preds"]:
            m = rf.group_metrics(con, k, rf.pred_of, reps=rf.REPS)
            res["rows"][k] = {"label": f"{k} (Table II)", "trained_on_all_rows": {"mcc": m.get("mcc"), "mcc_ci95": m.get("mcc_ci95"), "accuracy": m.get("accuracy"), "balanced_accuracy": m.get("balanced_accuracy"), "coverage": m.get("coverage")},
                              "trained_on_contested_only": "not recomputed (fine-tuning on CPU is not feasible; needs the GPU)"}
    (OUT / "supervised_both_ways.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    f = lambda d: "n/a" if not isinstance(d, dict) or d.get("mcc") is None else f"{d['mcc']:+.3f} ({d['mcc_ci95'][0]:+.3f} to {d['mcc_ci95'][1]:+.3f})"  # noqa: E731
    sh = lambda d: "" if not isinstance(d, dict) or d.get("predicted_claimant_share") is None else f"{100 * d['predicted_claimant_share']:.0f}%"  # noqa: E731
    L = ["# Supervised rows trained two ways (DEV only; contested MCC, court-cluster 95% CI)", "",
         f"Scored on {res['n_contested']:,} contested rows (claimant won {100 * res['claimant_rate_contested']:.1f}%). Setup ALL = trained on all {res['n_all_rows']:,} registered winner-task rows (claimant share {100 * res['claimant_rate_all_rows_weighted']:.1f}% weighted, {100 * res['claimant_rate_all_rows_unweighted']:.1f}% unweighted); setup CONTESTED = trained on the training folds' contested rows only. Same five registered court-grouped folds.", "",
         "| row | trained on all rows | predicts claimant | trained on contested only | predicts claimant |", "|---|---|---|---|---|"]
    for k, o in res["rows"].items():
        L.append(f"| {o['label']} | {f(o['trained_on_all_rows'])} | {sh(o['trained_on_all_rows'])} | {f(o['trained_on_contested_only']) if isinstance(o['trained_on_contested_only'], dict) else o['trained_on_contested_only']} | {sh(o['trained_on_contested_only']) if isinstance(o['trained_on_contested_only'], dict) else ''} |")
    (OUT / "SUPERVISED_BOTH_WAYS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
