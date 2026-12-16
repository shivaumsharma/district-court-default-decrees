"""A1 (registration entry 'A3 and A1', 30 Nov 2026): do "accordingly", "decreed with costs" and "dismissed with costs" in the extract explain the held-out results?

Counts and stored predictions only. No model call, nothing rescored; H1 and H2 were scored once and nothing here replaces those results. Rows = the H1 and H2 fully contested rows that
have a v2 extract (629 and 1,337), exactly the rows of the paired comparisons (checked with assert_same_rows). The TF-IDF model is the one of scripts/h2_extra.py (fitted on dev extracts).

Run:  python -X utf8 audits/own/a1_phrase_leakage.py     (about 10 minutes)
Output: audits/own/a1_phrase_leakage.md and .json, and audits/own/a1_flagged_sentences_PRIVATE.txt (judgment text; git-ignored; never to leave this machine).
"""
from __future__ import annotations

import json
import os
import random
import re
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
import scripts.paper1_review_fixes as rf  # noqa: E402
from a3_missing_extracts import boot_rate_diff, wilson  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402
from scripts.row_set_guard import assert_same_rows  # noqa: E402

REPS, SEED = 10000, 20261130
COST = r"(?:the\s+|full\s+|proportionate\s+|exemplary\s+)?costs?\b"
FLAGS = {
    "accordingly": re.compile(r"\baccordingly\b", re.I),
    "decreed with costs": re.compile(r"\bdecreed[\s,;:.\-]{0,3}(?:with|along\s+with)[\s,]{0,3}" + COST, re.I),
    "dismissed with costs": re.compile(r"\bdismissed[\s,;:.\-]{0,3}(?:with|along\s+with)[\s,]{0,3}" + COST, re.I),
}
DEFS = {"any of the three (primary)": ["accordingly", "decreed with costs", "dismissed with costs"], "costs phrases only": ["decreed with costs", "dismissed with costs"], "accordingly only": ["accordingly"]}


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "").replace(" ", " ")).strip()


def flags_of(text: str) -> set:
    return {k for k, rx in FLAGS.items() if rx.search(text)}


def load_rows():
    import scripts.paper1_supervised  # noqa: F401  (loaded by rf)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    sup, an = rf.sup, rf.an
    v, _ctx = rf.load_view("v1")
    con = [r for r in v if r["ending"] in an.CONTESTED]
    ext = sup.v2_extract_map()
    have = [r for r in con if ext.get(r["case_id"])]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True, stop_words="english")
    lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", solver="liblinear").fit(vec.fit_transform([ext[r["case_id"]] for r in have]), np.array([bool(r["y"]) for r in have]))
    out = {}
    thr = None
    for name, d in (("H1", h2.DIR1), ("H2", h2.DIR2)):
        hs, _L, newx, pcat, rows = h2.rows_for(d, False)
        enc, ctm, thr, _ = hs.dev_fits()
        ck = dd.Checkpoint(h2.DATA / "paper1" / d / "chh2_checkpoint.jsonl")
        recs = []
        for r in rows:
            z = ck.get("C", r["case_id"])
            if not (isinstance(z, dict) and z.get("claimant_win_probability") is not None):
                continue
            X = enc.transform(np.array([[str(pcat[r["case_id"]])]]))
            recs.append({"id": r["case_id"], "set": name, "y": bool(r["y"]), "court": r["complex"], "text": norm(newx[r["case_id"]]), "z": float(z["claimant_win_probability"]),
                         "ct": float(ctm.predict_proba(X)[:, 1][0]), "ctb": bool(ctm.predict(X)[0]), "tf": float(lr.predict_proba(vec.transform([newx[r["case_id"]]]))[:, 1][0])})
        assert_same_rows({"rows with a v2 extract": [r["case_id"] for r in rows], "rows analysed (parsed Sarvam answer)": [r["id"] for r in recs]}, context=name)
        out[name] = recs
    return out, thr


def metrics(R: list, thr: float) -> dict:
    y = np.array([r["y"] for r in R])
    courts = [r["court"] for r in R]
    res = {"n": len(R), "courts": len(set(courts)), "claimant_rate": float(y.mean()) if len(R) else None}
    if len(R) < 10 or len(set(y.tolist())) < 2 or len(set(courts)) < 2:
        res["not_scored"] = "fewer than 10 rows, one outcome class or one court"
        return res
    bt = Boot(courts, reps=REPS)
    sc = {"case type": (np.array([r["ctb"] for r in R]), np.array([r["ct"] for r in R])), "TF-IDF": (np.array([r["tf"] for r in R]) > 0.5, np.array([r["tf"] for r in R])),
          "Sarvam (frozen prompt)": (np.array([r["z"] for r in R]) > thr, np.array([r["z"] for r in R]))}
    mb, ab = {}, {}
    for k, (pred, s) in sc.items():
        mb[k] = bt.mcc(y, pred)
        ab[k] = d6.boot_auc(y, s, courts, reps=REPS)                   # same seed for every method: paired
        a = float(d6.auc_weighted(y, s, np.ones(len(y))))
        res[k] = {"mcc": mcc1(y, pred), "mcc_ci95": ci(mb[k]), "auroc": a, "auroc_ci95": [float(np.nanpercentile(ab[k], 2.5)), float(np.nanpercentile(ab[k], 97.5))]}
    for k in ("TF-IDF", "Sarvam (frozen prompt)"):
        d_auc = ab[k] - ab["case type"]
        res[f"{k} minus case type"] = {"auroc_diff": res[k]["auroc"] - res["case type"]["auroc"], "auroc_diff_ci95": [float(np.nanpercentile(d_auc, 2.5)), float(np.nanpercentile(d_auc, 97.5))],
                                       "mcc_diff": res[k]["mcc"] - res["case type"]["mcc"], "mcc_diff_ci95": ci(mb[k] - mb["case type"])}
    return res


def sentence_of(text: str, m: re.Match) -> str:
    starts = [0] + [x.end() for x in re.finditer(r"(?<=[.?!])\s+(?=[A-Z0-9(\"'])", text[: m.start()])]
    a = starts[-1]
    e = re.search(r"[.?!](?=\s+[A-Z0-9(\"']|\s*$)", text[m.end():])
    b = m.end() + (e.end() if e else min(300, len(text) - m.end()))
    s = text[a:b]
    if len(s) > 700:
        lo = max(a, m.start() - 350)
        s = "..." + text[lo: min(len(text), m.end() + 350)] + "..."
    return s


def main() -> int:
    data, thr = load_rows()
    # reproduction check: the unflagged analysis must start from numbers that reproduce the stored H2 extension
    stored = json.loads((rf.OUT / "h2_extra.json").read_text(encoding="utf-8"))
    chk = {}
    for name, R in (("H2 fully contested", data["H2"]), ("H1+H2 fully contested", data["H1"] + data["H2"])):
        y = np.array([r["y"] for r in R])
        a_tf = float(d6.auc_weighted(y, np.array([r["tf"] for r in R]), np.ones(len(y))))
        a_ct = float(d6.auc_weighted(y, np.array([r["ct"] for r in R]), np.ones(len(y))))
        chk[name] = {"auroc_tfidf": a_tf, "stored_tfidf": stored[name]["auroc_tfidf"], "auroc_case_type": a_ct, "stored_case_type": stored[name]["auroc_case_type"],
                     "reproduces": abs(a_tf - stored[name]["auroc_tfidf"]) < 1e-9 and abs(a_ct - stored[name]["auroc_case_type"]) < 1e-9}
    assert all(v["reproduces"] for v in chk.values()), f"stored H2 extension does not reproduce: {chk}"

    sets = {"H1": data["H1"], "H2": data["H2"], "H1+H2": data["H1"] + data["H2"]}
    for R in sets.values():
        for r in R:
            r["flags"] = flags_of(r["text"])
    res = {"reproduction_check": chk, "threshold_sarvam": thr, "per_pattern": {}, "share": {}, "win_rate": {}, "metrics": {}, "sensitivity": {}}
    for sname, R in sets.items():
        res["per_pattern"][sname] = {k: sum(1 for r in R if k in r["flags"]) for k in FLAGS}
        for dname, keys in DEFS.items():
            fl = [r for r in R if r["flags"] & set(keys)]
            un = [r for r in R if not (r["flags"] & set(keys))]
            if dname.startswith("any"):
                yf = np.array([r["y"] for r in fl]); yu = np.array([r["y"] for r in un])
                res["share"][sname] = {"n": len(R), "flagged": len(fl), "share": len(fl) / len(R), "wilson": wilson(len(fl), len(R))}
                res["win_rate"][sname] = {"flagged": {"n": len(fl), "rate": float(yf.mean()) if len(fl) else None, "wilson": wilson(int(yf.sum()), len(fl))},
                                          "unflagged": {"n": len(un), "rate": float(yu.mean()) if len(un) else None, "wilson": wilson(int(yu.sum()), len(un))},
                                          "flagged_minus_unflagged": boot_rate_diff([r["court"] for r in fl], yf, [r["court"] for r in un], yu) if len(fl) and len(un) else None}
                res["metrics"][sname] = {"all rows": metrics(R, thr), "flagged": metrics(fl, thr), "unflagged": metrics(un, thr)}
            elif sname in ("H2", "H1+H2"):
                res["sensitivity"].setdefault(sname, {})[dname] = {"flagged_n": len(fl), "unflagged": {k: v for k, v in metrics(un, thr).items() if "minus" in k or k in ("n", "courts")}}
    # ten random flagged sentences
    rng = random.Random(SEED)
    flagged = sorted([r for r in sets["H1+H2"] if r["flags"]], key=lambda r: r["id"])
    pick = rng.sample(flagged, min(10, len(flagged)))
    sentences = []
    for r in pick:
        k = sorted(r["flags"])[0]
        m = FLAGS[k].search(r["text"])
        sentences.append({"set": r["set"], "id": r["id"], "winner": "claimant" if r["y"] else "respondent", "all_flags": sorted(r["flags"]), "phrase": k, "sentence": sentence_of(r["text"], m)})
    (HERE / "a1_flagged_sentences_PRIVATE.txt").write_text("\n\n".join(f"{i + 1}. [{s['set']} | {s['id']} | winner: {s['winner']} | flags: {', '.join(s['all_flags'])}]\n{s['sentence']}" for i, s in enumerate(sentences)) + "\n", encoding="utf-8")
    res["sentences_file"] = "audits/own/a1_flagged_sentences_PRIVATE.txt (git-ignored; judgment text)"
    (HERE / "a1_phrase_leakage.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")

    P = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    S = lambda x: "n/a" if x is None or x != x else f"{x:+.3f}"  # noqa: E731
    C = lambda a: "n/a" if a is None else f"{a[0]:+.3f} to {a[1]:+.3f}"  # noqa: E731
    U = lambda x: "n/a" if x is None or x != x else f"{x:.3f}"  # noqa: E731
    L = ["# A1: phrase-leakage test for \"accordingly\", \"decreed with costs\" and \"dismissed with costs\"", "",
         "Generated by `audits/own/a1_phrase_leakage.py` (registration entry 'A3 and A1', 30 Nov 2026). Stored predictions only; no model call; nothing rescored. Rows: H1 and H2 fully contested rows with a v2 extract (629 and 1,337); every paired comparison uses these rows (assert_same_rows passed). "
         "Patterns (case-insensitive, whitespace, comma and line-break variants; text normalised to single spaces): `accordingly`; `decreed` + up to 3 of space, comma, semicolon, colon, full stop or hyphen + `with` or `along with` + optional `the`, `full`, `proportionate` or `exemplary` + `cost(s)`; the same for `dismissed`. "
         "A row is flagged when its extract matches any of the three (primary definition). Court-cluster bootstrap, 10,000 replicates; MCC thresholds as scored (Sarvam dev-wide " + f"{thr:.2f}" + ", TF-IDF 0.5, case type = the categoriser's decision); AUROC difference uses paired draws.", "",
         "Reproduction check: the TF-IDF and case-type AUROCs computed here equal the stored `h2_extra.json` values to 1e-9 (" + "; ".join(f"{k}: TF-IDF {v['auroc_tfidf']:.3f}, case type {v['auroc_case_type']:.3f}" for k, v in chk.items()) + ").", "",
         "## 1. Share flagged and claimant win rate", "", "| Set | Rows | Flagged | Share flagged (Wilson) | accordingly | decreed with costs | dismissed with costs | Claimant rate flagged | Claimant rate unflagged | Flagged minus unflagged (court-cluster 95% CI) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sname in sets:
        s, w, pp = res["share"][sname], res["win_rate"][sname], res["per_pattern"][sname]
        dm = w["flagged_minus_unflagged"]
        L.append(f"| {sname} | {s['n']:,} | {s['flagged']:,} | {P(s['share'])} ({P(s['wilson'][0])} to {P(s['wilson'][1])}) | {pp['accordingly']:,} | {pp['decreed with costs']:,} | {pp['dismissed with costs']:,} | "
                 f"{P(w['flagged']['rate'])} (n {w['flagged']['n']:,}) | {P(w['unflagged']['rate'])} (n {w['unflagged']['n']:,}) | " + (f"{100 * dm['diff']:+.1f} pts ({100 * dm['ci95'][0]:+.1f} to {100 * dm['ci95'][1]:+.1f})" if dm else "n/a") + " |")
    L += ["", "## 2. MCC and AUROC on flagged and unflagged rows (court-cluster 95% CI)", ""]
    for sname in sets:
        L += [f"### {sname}", "", "| Rows | n (courts) | Claimant rate | Method | MCC (95% CI) | AUROC (95% CI) |", "|---|---|---|---|---|---|"]
        for sub in ("all rows", "flagged", "unflagged"):
            m = res["metrics"][sname][sub]
            if "not_scored" in m:
                L.append(f"| {sub} | {m['n']} ({m['courts']}) | {P(m['claimant_rate'])} | not scored: {m['not_scored']} | | |")
                continue
            for k in ("case type", "TF-IDF", "Sarvam (frozen prompt)"):
                L.append(f"| {sub} | {m['n']:,} ({m['courts']}) | {P(m['claimant_rate'])} | {k} | {S(m[k]['mcc'])} ({C(m[k]['mcc_ci95'])}) | {U(m[k]['auroc'])} ({U(m[k]['auroc_ci95'][0])} to {U(m[k]['auroc_ci95'][1])}) |")
        L += ["", "Differences against case type (paired):", "", "| Rows | Method minus case type | AUROC difference (95% CI) | MCC difference (95% CI) |", "|---|---|---|---|"]
        for sub in ("all rows", "flagged", "unflagged"):
            m = res["metrics"][sname][sub]
            if "not_scored" in m:
                continue
            for k in ("TF-IDF", "Sarvam (frozen prompt)"):
                d = m[f"{k} minus case type"]
                L.append(f"| {sub} | {k} | {S(d['auroc_diff'])} ({C(d['auroc_diff_ci95'])}) | {S(d['mcc_diff'])} ({C(d['mcc_diff_ci95'])}) |")
        L.append("")
    L += ["## 3. Sensitivity: which phrase matters (unflagged rows under each flag definition; TF-IDF and Sarvam minus case type)", "", "| Set | Flag definition | Flagged rows | Unflagged n | TF-IDF minus case type, AUROC (95% CI) | Sarvam minus case type, AUROC (95% CI) |", "|---|---|---|---|---|---|"]
    for sname in ("H2", "H1+H2"):
        for dname, v in res["sensitivity"][sname].items():
            u = v["unflagged"]
            t, z = u.get("TF-IDF minus case type"), u.get("Sarvam (frozen prompt) minus case type")
            L.append(f"| {sname} | {dname} | {v['flagged_n']:,} | {u['n']:,} | " + (f"{S(t['auroc_diff'])} ({C(t['auroc_diff_ci95'])})" if t else "n/a") + " | " + (f"{S(z['auroc_diff'])} ({C(z['auroc_diff_ci95'])})" if z else "n/a") + " |")
    L += ["", "The primary definition's rows are in section 2. Ten random flagged sentences (seed 20261130) are in `audits/own/a1_flagged_sentences_PRIVATE.txt` (judgment text; git-ignored).", "",
          "Not claimed: that a flagged phrase is leakage. Plaints pray for a decree with costs and written statements ask for dismissal with costs, so a match can be a pleading. No decision rule is attached to these numbers.", ""]
    (HERE / "a1_phrase_leakage.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("\n=== 10 RANDOM FLAGGED SENTENCES (seed 20261130) ===\n")
    print((HERE / "a1_flagged_sentences_PRIVATE.txt").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
