"""E1 replication on a new state with the FROZEN functions (docs/paper/PREREGISTRATION.md: 24 Nov 2026 14:44 entry (Delhi), 14:52 entry (Karnataka, Kerala descriptive-only), 14:55 addendum (C+H2 amount)).
DEV rules unchanged; no function is patched: a function that cannot be applied is reported as failed, not adapted. Raw text stays in the git-ignored cache and is never printed.

  python -m scripts.e1_delhi layers <dir name> <label> <full|descriptive>     frozen tags, filters, fully contested rule, base rates, always-claimant, models (full) or procedure-only only (descriptive)
  python -m scripts.e1_delhi count  <dir name> <label>                         exact English civil-suit counts only (the 14:52 cutoff); no tag is computed
  python -m scripts.e1_delhi chh2   <dir name> <label>                         frozen C+H2 prompt on a seeded sample of at most 500 fully contested cases (Sarvam, cap Rs 100)

Outputs: data_cache/paper1/<dir>/layers.json, chh2.json and docs/paper/E1_<LABEL>.md
"""
from __future__ import annotations

import collections
import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
DATA = Path(__file__).resolve().parent.parent / "data_cache"
ROOT = Path(__file__).resolve().parents[2]
TAG_WINNER = {"ex_parte_decreed": True, "decreed": True, "dismissed": False}
CONTESTED = ("decreed", "dismissed")
EXPARTE_ANY = re.compile(r"\bex[\s\-]?parte\b|\bexparte\b", re.I)


def pc(x: float) -> str:
    return f"{100 * x:.1f}%"


def load_cases(dirname: str) -> list[dict]:
    from scripts.e1_language_probe import script_shares

    rows = []
    for ln in (DATA / "paper1" / dirname / "texts.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            ss = script_shares(r["text"])
            r["latin_share"] = ss["latin_share"]
            r["alpha_chars"] = ss["alpha_chars"]
            rows.append(r)
    return rows


def frozen_layers(rows: list[dict]) -> list[dict]:
    """Every frozen function applied unchanged to the raw text of each case."""
    from scripts import input_quality as iq
    from scripts.extract_respondent_appearance import appearance
    from scripts.paper1_fully_contested import kept_from
    from scripts.paper1_m0_scan import DW, EX_B, EX_D, WS_FILED
    from scripts.paper1_s_checks import S3_PATTERNS, compiled
    from scripts.procedural_cue_probe import cue_features, is_operative, pre_cut, sentences
    from scripts.source_district_court_judgments import classify_disposal
    from scripts.tag_rule_v2 import classify_disposal_v2

    c3 = compiled(S3_PATTERNS)
    out = []
    for r in rows:
        raw = r["text"]
        english = (r["latin_share"] or 0) >= 0.85
        d = {"case_id": r["case_id"], "complex": r["complex"], "case_type": r["case_type"], "members": r["members"], "chars": r["chars"], "english": english}
        if english and raw.strip():
            d["v1"], d["v2"], d["doc_type"] = classify_disposal(raw), classify_disposal_v2(raw), iq.doc_type(raw)
            d["y"] = TAG_WINNER.get(d["v1"])
            if d["v1"] in CONTESTED and len(raw) >= 300:
                f = cue_features(raw)
                cut = pre_cut(raw)
                body = " ".join(s for _a, _b, s in sentences(cut[0]) if is_operative(s) is None) if cut is not None else ""
                A = appearance(raw)["appeared"] is True
                B = bool(WS_FILED.search(raw)) or bool(DW.search(raw)) or bool(EX_B.search(raw) or EX_D.search(raw))
                cue = {"ex_parte_set": bool(f["ex_parte_set"]), "ex_parte_word": bool(f["ex_parte_word"]), "absence_phrases": f["absence_phrases"] > 0, "not_represented": bool(f["not_represented"]),
                       "ws_not_filed": bool(f["ws_not_filed"]), "appearance_false": bool(f["appearance_false"]), "S3_in_pre_decision_text": any(rx.search(body) for _n, rx in c3), "ex_parte_anywhere_in_text": bool(EXPARTE_ANY.search(raw))}
                d.update({"A": A, "B": B, "cue_any": any(cue.values()), "kept": kept_from(A, B, cue)})
        out.append(d)
    return out


def base_layers(L: list[dict]) -> dict:
    eng = [d for d in L if d["english"] and "v1" in d]
    win = [d for d in eng if d["y"] is not None]
    judg = [d for d in win if d["doc_type"] == "judgment"]
    con = [d for d in judg if d["v1"] in CONTESTED]
    fc = [d for d in con if d.get("kept")]
    rate = lambda rs: (sum(bool(d["y"]) for d in rs) / len(rs)) if rs else None  # noqa: E731
    res = {"cases_with_text": len(L), "english_latin_share_85": len(eng), "not_english_or_empty": len(L) - len(eng),
           "ending_mix_v1": dict(collections.Counter(d["v1"] for d in eng)), "ending_mix_v2": dict(collections.Counter(d["v2"] for d in eng)),
           "doc_type": dict(collections.Counter(d["doc_type"] for d in eng)),
           "v1_v2_disagree": sum(d["v1"] != d["v2"] for d in eng),
           "layers": {"winner_task_rows (v1 decreed, ex parte, dismissed)": {"n": len(win), "claimant_rate": rate(win)},
                      "after fact-free filter (doc_type judgment)": {"n": len(judg), "claimant_rate": rate(judg), "ex_parte_share": (sum(d["v1"] == "ex_parte_decreed" for d in judg) / len(judg)) if judg else None},
                      "contested (v1 decreed or dismissed)": {"n": len(con), "claimant_rate": rate(con)},
                      "fully contested": {"n": len(fc), "claimant_rate": rate(fc)}}}
    res["always_claimant_accuracy"] = {"winner_task_rows_pooled_unweighted": rate(judg), "contested": rate(con), "fully_contested": rate(fc)}
    res["tag_rule_health"] = {"unknown_or_other_share_of_english": (sum(d["v1"] not in ("decreed", "ex_parte_decreed", "dismissed") for d in eng) / len(eng)) if eng else None,
                              "winner_task_share_of_english": len(win) / len(eng) if eng else None}
    return res, judg, con, fc


def fit_proc_apts():
    """Procedure-only LR as in sup.procedure_only_oof, trained on the AP/Telangana CONTESTED dev rows (canonical)."""
    import scripts.paper1_review_fixes as rf
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from scripts.procedural_cue_probe import FEATURES, cue_features

    v, ctx = rf.load_view("v1")
    rows = [r for r in v if r["ending"] in CONTESTED]
    feats = [cue_features(ctx["raw"].get(r["case_id"])) for r in rows]
    use = np.array([bool(f["usable"]) for f in feats])
    X = np.log1p(np.array([[f[k] for k in FEATURES] for f in feats], dtype=float))
    y = np.array([r["y"] for r in rows], bool)
    sc = StandardScaler().fit(X[use])
    m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(X[use]), y[use])
    texts = {r["case_id"]: ctx["raw"].get(r["case_id"]) for r in rows}
    return sc, m, rows, texts


def proc_features(texts: list[str]):
    from scripts.procedural_cue_probe import FEATURES, cue_features

    feats = [cue_features(t) for t in texts]
    return np.array([bool(f["usable"]) for f in feats]), np.log1p(np.array([[f[k] for k in FEATURES] for f in feats], dtype=float))


def group_folds(groups: list[str], y: np.ndarray, k: int = 5, seed: int = 11) -> np.ndarray:
    from sklearn.model_selection import StratifiedGroupKFold

    f = np.full(len(groups), -1)
    for i, (_, te) in enumerate(StratifiedGroupKFold(n_splits=min(k, len(set(groups))), shuffle=True, random_state=seed).split(np.zeros(len(y)), y, np.array(groups))):
        f[te] = i
    return f


def mcc_row(Boot, ci, mcc1, y, pred, courts) -> dict:
    bt = Boot(courts)
    b = bt.mcc(y, pred)
    return {"n": int(len(y)), "mcc": mcc1(y, pred), "ci95": ci(b), "clusters": len(set(courts))}


def cmd_count(dirname: str, label: str) -> int:
    """Exact counts for the 14:52 cutoff: no tag, no outcome is computed."""
    from scripts import input_quality as iq

    rows = load_cases(dirname)
    notext = [r for r in rows if r["chars"] < 200]
    indic = [r for r in rows if r["chars"] >= 200 and (r["latin_share"] or 0) < 0.5]
    eng = [r for r in rows if r["chars"] >= 200 and (r["latin_share"] or 0) >= 0.85]
    eng_j = [r for r in eng if iq.doc_type(r["text"]) == "judgment"]
    res = {"label": label, "cases_with_members": len(rows), "no_text_layer_or_under_200_chars": len(notext), "indic_or_mixed_under_50pct_latin": len(indic), "english_85pct_latin": len(eng),
           "english_civil_suits_judgment_type": len(eng_j), "cutoff": 400, "descriptive_replication": len(eng_j) >= 400}
    (DATA / "paper1" / dirname / "counts.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))
    return 0


def cmd_layers(dirname: str, label: str, mode: str) -> int:
    from scripts.paper1_bundle_posthoc import Boot, ci, mcc1

    rows = load_cases(dirname)
    L = frozen_layers(rows)
    res, judg, con, fc = base_layers(L)
    res["label"], res["mode"] = label, mode
    by_id = {r["case_id"]: r for r in rows}
    res["complexes"] = len({d["complex"] for d in con})
    res["models"] = {}
    sc, m, ap_rows, ap_texts = fit_proc_apts()
    for name, subset in (("all contested", con), ("fully contested", fc)):
        if len(subset) < 20:
            res["models"][f"procedure-only (AP/Telangana-trained) | {name}"] = {"n": len(subset), "not_scored": "fewer than 20 rows"}
            continue
        use, X = proc_features([by_id[d["case_id"]]["text"] for d in subset])
        y = np.array([d["y"] for d in subset], bool)
        pred = np.zeros(len(subset), bool)
        pred[use] = m.predict(sc.transform(X[use]))
        courts = [d["complex"] for d in subset]
        if use.sum() >= 20:
            r = mcc_row(Boot, ci, mcc1, y[use], pred[use], [c for c, u in zip(courts, use) if u])
            r["coverage"] = float(use.mean())
            res["models"][f"procedure-only (AP/Telangana-trained) | {name}"] = r
        else:
            res["models"][f"procedure-only (AP/Telangana-trained) | {name}"] = {"n": int(use.sum()), "not_scored": "fewer than 20 usable rows"}
    if mode == "full" and len(con) >= 100:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        from scripts.extractive_v3 import build_one_v3

        courts_all = [d["complex"] for d in con]
        y_all = np.array([d["y"] for d in con], bool)
        folds = group_folds(courts_all, y_all)
        fcset = {d["case_id"] for d in fc}
        # (a) procedure-only within the new state, trained on its contested rows only
        use, X = proc_features([by_id[d["case_id"]]["text"] for d in con])
        p_in = np.zeros(len(con), bool)
        for f in sorted(set(folds)):
            tr, te = np.where((folds != f) & use)[0], np.where((folds == f) & use)[0]
            if len(set(y_all[tr])) < 2 or len(te) == 0:
                continue
            s2 = StandardScaler().fit(X[tr])
            p_in[te] = LogisticRegression(max_iter=1000, class_weight="balanced").fit(s2.transform(X[tr]), y_all[tr]).predict(s2.transform(X[te]))
        # (b) case type (the metadata code) within the new state
        cats = np.array([[d["case_type"] or "?"] for d in con])
        p_ct = np.zeros(len(con), bool)
        for f in sorted(set(folds)):
            tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
            if len(set(y_all[tr])) < 2 or len(te) == 0:
                continue
            enc = OneHotEncoder(handle_unknown="ignore").fit(cats[tr])
            p_ct[te] = LogisticRegression(class_weight="balanced", C=1.0, solver="liblinear").fit(enc.transform(cats[tr]), y_all[tr]).predict(enc.transform(cats[te]))
        # (c) TF-IDF + LR (class-balanced L1 settings) on the v3 extracts
        ex_new = [build_one_v3(d["case_id"], by_id[d["case_id"]]["text"], d["v1"]) for d in con]
        ok_new = np.array([e.get("method") == "rule" and bool(e.get("text")) for e in ex_new])
        txt_new = [e.get("text") or "" for e in ex_new]
        ex_ap = [build_one_v3(r["case_id"], ap_texts[r["case_id"]], r["ending"]) for r in ap_rows]
        ok_ap = np.array([e.get("method") == "rule" and bool(e.get("text")) for e in ex_ap])
        y_ap = np.array([r["y"] for r in ap_rows], bool)

        def tfidf_fit(train_txt, train_y):
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True, stop_words="english")
            lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", solver="liblinear").fit(vec.fit_transform(train_txt), train_y)
            return vec, lr
        vec, lr = tfidf_fit([t for t, o in zip((e.get("text") or "" for e in ex_ap), ok_ap) if o], y_ap[ok_ap])
        p_tf_ap = np.zeros(len(con), bool)
        p_tf_ap[ok_new] = lr.predict(vec.transform([t for t, o in zip(txt_new, ok_new) if o]))
        p_tf_in = np.zeros(len(con), bool)
        for f in sorted(set(folds)):
            tr, te = np.where((folds != f) & ok_new)[0], np.where((folds == f) & ok_new)[0]
            if len(set(y_all[tr])) < 2 or len(te) == 0:
                continue
            v2_, l2_ = tfidf_fit([txt_new[i] for i in tr], y_all[tr])
            p_tf_in[te] = l2_.predict(v2_.transform([txt_new[i] for i in te]))
        for mname, pred, usable in (("procedure-only (within the state, court-grouped CV)", p_in, use), ("case type (metadata code, within the state, court-grouped CV)", p_ct, np.ones(len(con), bool)),
                                    ("TF-IDF+LR on v3 extracts (AP/Telangana-trained)", p_tf_ap, ok_new), ("TF-IDF+LR on v3 extracts (within the state, court-grouped CV)", p_tf_in, ok_new)):
            for name, sel in (("all contested", np.ones(len(con), bool)), ("fully contested", np.array([d["case_id"] in fcset for d in con]))):
                mk = sel & usable
                if mk.sum() < 20:
                    res["models"][f"{mname} | {name}"] = {"n": int(mk.sum()), "not_scored": "fewer than 20 usable rows"}
                    continue
                r = mcc_row(Boot, ci, mcc1, y_all[mk], pred[mk], [c for c, k in zip(courts_all, mk) if k])
                r["coverage_of_rows"] = float(mk.sum() / sel.sum())
                res["models"][f"{mname} | {name}"] = r
        res["v3_extract_coverage"] = {"state": float(ok_new.mean()), "ap_telangana_contested_dev": float(ok_ap.mean())}
    out = DATA / "paper1" / dirname
    (out / "layers.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    json.dump([{k: v for k, v in d.items()} for d in L], open(out / "case_layers.json", "w"))          # per-case tags and flags only; no text
    write_md(label, res)
    print(json.dumps({"label": label, "cases": res["cases_with_text"], "english": res["english_latin_share_85"], "winner_rows": res["layers"]["winner_task_rows (v1 decreed, ex parte, dismissed)"]["n"],
                      "contested": res["layers"]["contested (v1 decreed or dismissed)"]["n"], "fully_contested": res["layers"]["fully contested"]["n"]}))
    return 0


def write_md(label: str, res: dict) -> None:
    L = [f"# E1 replication: {label} (frozen functions, DEV rules unchanged; no text printed)", "", f"Cases with text: {res['cases_with_text']:,}; English (at least 85% Latin letters): {res['english_latin_share_85']:,}; not English or empty: {res['not_english_or_empty']:,}.", "",
         "Ending mix over English cases, v1: " + ", ".join(f"{k} {v}" for k, v in sorted(res["ending_mix_v1"].items(), key=lambda kv: -kv[1])) + ".", "",
         "Ending mix, v2: " + ", ".join(f"{k} {v}" for k, v in sorted(res["ending_mix_v2"].items(), key=lambda kv: -kv[1])) + f"; v1 and v2 disagree on {res['v1_v2_disagree']}.", "",
         "Document type (fact-free filter keeps 'judgment'): " + ", ".join(f"{k} {v}" for k, v in res["doc_type"].items()) + ".", "",
         f"Tag-rule health: share of English cases with no winner-task tag {pc(1 - res['tag_rule_health']['winner_task_share_of_english']) if res['tag_rule_health']['winner_task_share_of_english'] is not None else 'n/a'}.", "",
         "| layer | n | claimant rate |", "|---|---|---|"]
    for k, d in res["layers"].items():
        L.append(f"| {k} | {d['n']:,} | {pc(d['claimant_rate']) if d['claimant_rate'] is not None else 'n/a'} |")
    a = res["always_claimant_accuracy"]
    L += ["", "Always-claimant accuracy (unweighted, every available case used): " + "; ".join(f"{k.replace('_', ' ')} {pc(v) if v is not None else 'n/a'}" for k, v in a.items()) + ".", "",
          f"Court clusters (complexes) among contested cases: {res['complexes']}.", "", "| model | rows | contested MCC (95% CI, complex clusters) | clusters |", "|---|---|---|---|"]
    for k, d in res["models"].items():
        if "mcc" in d:
            L.append(f"| {k} | {d['n']:,} | {d['mcc']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}) | {d['clusters']} |")
        else:
            L.append(f"| {k} | {d['n']:,} | not scored: {d['not_scored']} | |")
    if "v3_extract_coverage" in res:
        L += ["", f"v3 extract coverage: {pc(res['v3_extract_coverage']['state'])} of the state's contested cases; {pc(res['v3_extract_coverage']['ap_telangana_contested_dev'])} of the AP/Telangana contested dev rows."]
    (ROOT / "docs" / "paper" / f"E1_{label.upper().replace(' ', '_')}.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def cmd_chh2(dirname: str, label: str) -> int:
    from scripts import eval_models
    from scripts import paper1_bundle as pb
    from scripts import paper1_district_dev as dd
    from scripts import paper1_second_run as sr
    from scripts.extractive_inputs import build_one_v2
    from scripts.paper1_bundle_posthoc import Boot, ci, mcc1
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder

    import scripts.paper1_d6 as d6

    out = DATA / "paper1" / dirname
    L = {d["case_id"]: d for d in json.loads((out / "case_layers.json").read_text(encoding="utf-8"))}
    texts = {r["case_id"]: r["text"] for r in load_cases(dirname)}
    con = [d for d in L.values() if d.get("v1") in CONTESTED and d.get("doc_type") == "judgment"]
    fc = sorted([d for d in con if d.get("kept")], key=lambda d: d["case_id"])
    ext = {}
    for d in con:
        e = build_one_v2(d["case_id"], texts[d["case_id"]], d["v1"], None)
        ext[d["case_id"]] = {"case_id": d["case_id"], "text": e.get("text"), "method": e.get("method")}
    fc = [d for d in fc if ext[d["case_id"]]["text"]]
    sample = sorted(random.Random(20261125).sample(fc, min(500, len(fc))), key=lambda d: d["case_id"]) if fc else []
    print(json.dumps({"fully_contested_with_extract": len(fc), "sample": len(sample)}), flush=True)
    if len(sample) < 30:
        (out / "chh2.json").write_text(json.dumps({"not_run": "fewer than 30 fully contested cases with a v2 extract", "fully_contested_with_extract": len(fc)}), encoding="utf-8")
        return 0
    est = len(sample) * (1750 * 15 + 60 * 60) / 1e6                      # input about 1,750 tokens at Rs 15 per million, output about 60 tokens at Rs 60 per million (the bundle estimate)
    if est > 100:
        (out / "chh2.json").write_text(json.dumps({"not_run": f"estimated cost Rs {est:.0f} exceeds the Rs 100 guard"}), encoding="utf-8")
        return 0
    print(json.dumps({"estimated_cost_inr": round(est, 1)}), flush=True)
    cases = []
    for d in con:                                                         # priors use ALL contested cases of the state (out-of-fold by complex), as oof_priors does for the dev corpus
        cases.append({"case_id": d["case_id"], "category": d["case_type"] or "?", "source": {"court": d["complex"], "disposal": d["v1"]}, "case_description": ext[d["case_id"]]["text"] or "", "state": label})
    pri = pb.oof_priors(cases, [d["case_id"] for d in sample])
    run = [c for c in cases if c["case_id"] in {d["case_id"] for d in sample}]
    os.environ["DIGINYAYA_LLM_PROVIDER"] = "sarvam"
    eval_models.pin(use_llm=True)
    from app import llm
    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_e1.db")
    sr.setup_retrieval()
    from app import db
    db.init_db()
    os.environ["DIGINYAYA_USE_LLM"] = "1"
    ck = dd.Checkpoint(out / "chh2_checkpoint.jsonl")
    usage = dd.run_system("C", run, lambda c: pb.decide(c, pri[c["case_id"]], False, True, ext, llm.generate_json), ck, 5, llm, log_every=50, retry_rounds=3)
    cost = usage.get("cost_inr_excl_gst") or 0.0
    got = {c["case_id"]: ck.get("C", c["case_id"]) for c in run}
    ok = [c for c in run if isinstance(got[c["case_id"]], dict) and got[c["case_id"]].get("claimant_win_probability") is not None]
    y = np.array([L[c["case_id"]]["y"] for c in ok], bool)
    p = np.array([got[c["case_id"]]["claimant_win_probability"] for c in ok])
    courts = [L[c["case_id"]]["complex"] for c in ok]
    fold = pb.folds_by_court(run)
    fo = np.array([fold[pb.court_of(c)] for c in ok])
    pred = np.zeros(len(ok), bool)
    for f in sorted(set(fo)):
        tr, te = np.where(fo != f)[0], np.where(fo == f)[0]
        bs, bt_ = -2.0, 0.5
        for t in np.arange(0.05, 0.951, 0.01):
            mm = mcc1(y[tr], p[tr] > t) if len(tr) else -2.0
            if mm > bs + 1e-12:
                bs, bt_ = mm, float(t)
        pred[te] = p[te] > bt_
    cats = np.array([[L[c["case_id"]]["case_type"] or "?"] for c in ok])
    base = np.zeros(len(ok), bool)
    for f in sorted(set(fo)):
        tr, te = np.where(fo != f)[0], np.where(fo == f)[0]
        if len(set(y[tr])) < 2:
            continue
        enc = OneHotEncoder(handle_unknown="ignore").fit(cats[tr])
        base[te] = LogisticRegression(class_weight="balanced", C=1.0, solver="liblinear").fit(enc.transform(cats[tr]), y[tr]).predict(enc.transform(cats[te]))
    bt = Boot(courts)
    b1, b0 = bt.mcc(y, pred), bt.mcc(y, base)
    a1, a0 = d6.boot_auc(y, p, courts), d6.boot_auc(y, base.astype(float), courts)
    res = {"label": label, "sample": len(sample), "answered": len(ok), "cost_inr_excl_gst": cost, "claimant_rate": float(y.mean()), "mcc_H2": mcc1(y, pred), "mcc_H2_ci95": ci(b1), "mcc_case_type_same_rows_within_state": mcc1(y, base),
           "difference": mcc1(y, pred) - mcc1(y, base), "difference_ci95": ci(b1 - b0), "auroc": float(d6.auc_weighted(y, p, np.ones(len(y)))), "auroc_ci95": ci(a1), "auroc_case_type": float(d6.auc_weighted(y, base.astype(float), np.ones(len(y)))), "auroc_difference_ci95": ci(a1 - a0), "clusters": len(set(courts)),
           "note": "case type = the state's metadata code, trained out of fold by the same court folds (a within-state baseline; the AP/Telangana canonical case-type model is not applicable)"}
    (out / "chh2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    raise SystemExit(cmd_layers(a[1], a[2], a[3]) if a[0] == "layers" else cmd_count(a[1], a[2]) if a[0] == "count" else cmd_chh2(a[1], a[2]))
