"""H1 held-out Andhra Pradesh / Telangana set: tags, C+H2 run and the ONE scoring (docs/paper/PREREGISTRATION.md, entry H1). Every model is fit on DEV ONLY; nothing is fit, tuned or thresholded on this set.

  python -m scripts.heldout_apts_score tag   [dir] [label]   frozen tags and layers for ALL new cases (no LLM, no model): ending mix, base rates, scanned share by court. Writes tag_layers.json, case_layers.json, docs/paper/H1_TAGS.md
  python -m scripts.heldout_apts_score chh2  [dir]           Sarvam C+H2 on the fully contested new cases (dev-derived category and prior, fixed dev threshold not used here); cost guard Rs 600; resumable
  python -m scripts.heldout_apts_score bert  [dir]           frozen dev-trained InLegalBERT (head 512 window, v2 extract, trained on the dev contested rows) predicts the new contested cases (GPU; no outcome used)
  python -m scripts.heldout_apts_score score [dir] [label]   THE scoring, once: writes scored.lock at the end and refuses to run again. Nothing is printed before it finishes.
  add --dry on a COPY of the Delhi E1 data (dir heldout_dry) to test the code path: no lock, no Sarvam call, existing chh2_checkpoint.jsonl reused

Output: data_cache/paper1/<dir>/..., docs/paper/H1_TAGS.md, docs/paper/H1_HELDOUT_APTS.md (and docs/paper/E1_<LABEL>.md from the frozen E1 model rows)
"""
from __future__ import annotations

import collections
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
os.environ.setdefault("DIGINYAYA_RETRIEVAL", "keyword")
DATA = Path(__file__).resolve().parent.parent / "data_cache"
ROOT = Path(__file__).resolve().parents[2]
CONTESTED = ("decreed", "dismissed")
B = "indian-district-court-judgments-test"
COST_PER_CASE_INR = 0.112          # twice the Rs 0.056 per case measured on 39 Delhi cases
COST_GUARD_INR = 600.0
DEV_FC_RESULT = {"c_h2_mcc": 0.261, "case_type_mcc": 0.284, "difference": -0.024, "difference_ci95": [-0.045, 0.001], "rows": 1861}


def pc(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def dev_code_map() -> dict:
    """Most common DEV category among dev cases carrying the same metadata case-type code (normalised). Dev cases only: no test case is read."""
    f = DATA / "paper1" / "heldout_apts" / "dev_code_map.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    import boto3
    import pyarrow.parquet as pq
    from botocore import UNSIGNED
    from botocore.config import Config

    from scripts.e1_state_prep import norm

    man = json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))
    dev = set(man["dev_ids"])
    cat = {c["case_id"]: c.get("category") for c in json.loads((DATA / "eval_judgments_with_signals.json").read_text(encoding="utf-8")) if c.get("case_id") in dev}
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED, read_timeout=90, retries={"max_attempts": 4}), region_name="ap-south-1")
    cnt = collections.defaultdict(collections.Counter)
    for st in (2, 29):
        for y in range(2010, 2027):
            try:
                b = s3.get_object(Bucket=B, Key=f"metadata/parquet/year={y}/state={st}/cases.parquet")["Body"].read()
            except Exception:  # noqa: BLE001
                continue
            for r in pq.read_table(io.BytesIO(b), columns=["case_type", "cino"]).to_pylist():
                k = "DC-EVAL-" + str(r["cino"])
                if k in dev and cat.get(k):
                    cnt[norm(str(r["case_type"]).split(" - ")[0].strip())][cat[k]] += 1
    out = {code: c.most_common(1)[0][0] for code, c in cnt.items()}
    f.write_text(json.dumps(out), encoding="utf-8")
    return out


def dev_priors() -> dict:
    """category -> {n, claimant_rate} over ALL dev candidate-contested cases (v1 tag decreed or dismissed), as paper1_bundle.oof_priors but without the fold exclusion (no held-out outcome is used)."""
    import scripts.paper1_district_dev as dd
    from scripts import paper1_bundle as pb

    cases = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    con = [(c.get("category") or "?", pb.contested_label(c)) for c in cases if pb.contested_label(c) is not None]
    allr = [y for _c, y in con]
    by = collections.defaultdict(list)
    for c, y in con:
        by[c].append(y)
    return {"by": {c: {"n": len(v), "claimant_rate": sum(v) / len(v)} for c, v in by.items()}, "all": {"n": len(allr), "claimant_rate": sum(allr) / len(allr)}, "min_n": pb.MIN_PRIOR_N}


def prior_for(cat: str, pri: dict) -> dict:
    d = pri["by"].get(cat)
    if d and d["n"] >= pri["min_n"]:
        return {"category": cat, "n": d["n"], "claimant_rate": d["claimant_rate"], "scope": cat}
    return {"category": cat, "n": pri["all"]["n"], "claimant_rate": pri["all"]["claimant_rate"], "scope": "all civil suit types"}


def load_categoriser():
    """The dev categoriser of amendment 1 (scripts.heldout_apts_amend): TF-IDF + logistic regression on the v2 extract, fit on all dev registered-view rows, predicts the dev LLM-assigned category."""
    import pickle

    return pickle.load(open(DATA / "paper1" / "heldout_apts" / "dev_categoriser.pkl", "rb"))


def predicted_categories(ext: dict) -> dict:
    vec, m = load_categoriser()
    ids = sorted(ext)
    return dict(zip(ids, m.predict(vec.transform([ext[i] for i in ids])))) if ids else {}


def load_new_extracts(dirname: str) -> dict:
    f = DATA / "paper1" / dirname / "new_extracts_v2.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def category_of(case_type: str, cmap: dict) -> str:
    from scripts.e1_state_prep import norm

    return cmap.get(norm(case_type or ""), "?")


def cmd_tag(dirname: str, label: str) -> int:
    import scripts.e1_delhi as e1

    out = DATA / "paper1" / dirname
    rows = e1.load_cases(dirname)
    L = e1.frozen_layers(rows)
    res, judg, con, fc = e1.base_layers(L)
    res["label"] = label
    res["duplicate_case_ids"] = len(rows) - len({r["case_id"] for r in rows})      # must be 0 for the held-out set (ids are HO-<cino>); the Delhi E1 copy has some, which is why the dry run counts one fewer
    by_court = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by_court[r["complex"]][0] += 1
        by_court[r["complex"]][1] += int(r["chars"] < 200)
    sh = sorted(v[1] / v[0] for v in by_court.values())
    res["scanned_or_empty"] = {"cases_with_members": len(rows), "under_200_chars": sum(v[1] for v in by_court.values()), "courts": len(by_court),
                               "share_overall": sum(v[1] for v in by_court.values()) / max(1, len(rows)),
                               "court_share_quantiles": {q: sh[min(len(sh) - 1, int(q / 100 * len(sh)))] for q in (0, 10, 25, 50, 75, 90, 100)},
                               "courts_with_share_over_30pct": sum(1 for s in sh if s > 0.3)}
    res["courts_among_contested"] = len({d["complex"] for d in con})
    res["courts_among_fully_contested"] = len({d["complex"] for d in fc})
    from scripts.extractive_inputs import build_one_v2

    texts = {r["case_id"]: r["text"] for r in rows}
    ext = {}
    for d in con:
        e = build_one_v2(d["case_id"], texts[d["case_id"]], d["v1"], None)
        if e.get("text"):
            ext[d["case_id"]] = e["text"]
    (out / "new_extracts_v2.json").write_text(json.dumps(ext), encoding="utf-8")                  # rule-based, no model; read by chh2, bert and score
    from scripts.h1_gate import gate_flags                                                          # frozen rule-based approximation of the dev admission gate (entry 'H1 admission audit')

    gate = {d["case_id"]: gate_flags(texts[d["case_id"]], d["v1"], d["case_id"] in ext) for d in con}
    (out / "gate_flags.json").write_text(json.dumps(gate), encoding="utf-8")
    res["gate_pass_share"] = {"contested": len(con), "pass_all": sum(1 for f in gate.values() if f["pass"]), **{k: sum(1 for f in gate.values() if f[k]) for k in ("G1", "G2", "G4", "G5", "G6")},
                              "fully_contested": len(fc), "fully_contested_pass_all": sum(1 for d in fc if gate[d["case_id"]]["pass"])}
    res["v2_extract_coverage"] = {"contested": len(con), "with_v2_extract": len(ext), "fully_contested": len(fc), "fully_contested_with_v2_extract": sum(1 for d in fc if d["case_id"] in ext)}
    (out / "tag_layers.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    json.dump(L, open(out / "case_layers.json", "w"))
    (out / "scanned_by_court.csv").write_text("court,cases,under_200_chars\n" + "\n".join(f"{k},{v[0]},{v[1]}" for k, v in sorted(by_court.items())) + "\n", encoding="utf-8")
    lines = [f"# H1 tags for ALL new cases ({label}); frozen rules, no LLM, no model; no text printed", "",
             f"Cases with text: {res['cases_with_text']:,}; English (at least 85% Latin letters): {res['english_latin_share_85']:,}; not English or empty: {res['not_english_or_empty']:,}. Under 200 characters (scanned or empty): {res['scanned_or_empty']['under_200_chars']:,} of {len(rows):,} ({pc(res['scanned_or_empty']['share_overall'])}); courts with more than 30% scanned: {res['scanned_or_empty']['courts_with_share_over_30pct']} of {res['scanned_or_empty']['courts']}; court-level scanned share quantiles (0/10/25/50/75/90/100): {', '.join(pc(v) for v in res['scanned_or_empty']['court_share_quantiles'].values())}. Per-court counts: data_cache/paper1/{dirname}/scanned_by_court.csv.", "",
             "Ending mix v1: " + ", ".join(f"{k} {v}" for k, v in sorted(res["ending_mix_v1"].items(), key=lambda kv: -kv[1])) + ".", "",
             "Ending mix v2: " + ", ".join(f"{k} {v}" for k, v in sorted(res["ending_mix_v2"].items(), key=lambda kv: -kv[1])) + f"; v1 and v2 disagree on {res['v1_v2_disagree']}.", "",
             "Document type: " + ", ".join(f"{k} {v}" for k, v in res["doc_type"].items()) + ".", "",
             f"Share of English cases with no winner-task tag: {pc(1 - res['tag_rule_health']['winner_task_share_of_english']) if res['tag_rule_health']['winner_task_share_of_english'] is not None else 'n/a'}.", "",
             "| layer | n | claimant rate |", "|---|---|---|"]
    for k, d in res["layers"].items():
        lines.append(f"| {k} | {d['n']:,} | {pc(d['claimant_rate'])} |")
    a = res["always_claimant_accuracy"]
    lines += ["", "Always-claimant accuracy (unweighted): " + "; ".join(f"{k.replace('_', ' ')} {pc(v)}" for k, v in a.items()) + ".", "",
              f"Courts among contested cases: {res['courts_among_contested']}; among fully contested cases: {res['courts_among_fully_contested']}."]
    name = "H1_TAGS.md" if dirname == "heldout_apts" else ("H2_TAGS.md" if dirname == "heldout_apts2" else "H1_TAGS_DRY.md")
    (ROOT / "docs" / "paper" / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"label": label, "cases": res["cases_with_text"], "english": res["english_latin_share_85"], "winner_rows": res["layers"]["winner_task_rows (v1 decreed, ex parte, dismissed)"]["n"],
                      "contested": res["layers"]["contested (v1 decreed or dismissed)"]["n"], "fully_contested": res["layers"]["fully contested"]["n"], "scanned_share": res["scanned_or_empty"]["share_overall"]}))
    return 0


def cmd_chh2(dirname: str) -> int:
    from scripts import eval_models
    from scripts import paper1_bundle as pb
    from scripts import paper1_district_dev as dd
    from scripts import paper1_second_run as sr

    out = DATA / "paper1" / dirname
    L = {d["case_id"]: d for d in json.loads((out / "case_layers.json").read_text(encoding="utf-8"))}
    newx = load_new_extracts(dirname)
    fc = sorted([d for d in L.values() if d.get("v1") in CONTESTED and d.get("doc_type") == "judgment" and d.get("kept") and d["case_id"] in newx], key=lambda d: d["case_id"])
    ext = {d["case_id"]: {"case_id": d["case_id"], "text": newx[d["case_id"]], "method": "rule"} for d in fc}
    est = len(fc) * COST_PER_CASE_INR
    print(json.dumps({"fully_contested_with_v2_extract": len(fc), "estimated_cost_inr": round(est, 1)}), flush=True)
    if est > COST_GUARD_INR:
        (out / "chh2_not_run.json").write_text(json.dumps({"not_run": f"estimated cost Rs {est:.0f} exceeds the Rs {COST_GUARD_INR:.0f} guard; the author is asked"}), encoding="utf-8")
        return 3
    pri = dev_priors()
    pcat = predicted_categories({d["case_id"]: newx[d["case_id"]] for d in fc})        # amendment 1: the categoriser's category, not the metadata-code map (every new case carries the single code OS)
    cases, prior = [], {}
    for d in fc:
        cat = pcat[d["case_id"]]
        cases.append({"case_id": d["case_id"], "category": cat, "source": {"court": d["complex"], "disposal": d["v1"]}, "case_description": ext[d["case_id"]]["text"] or "", "state": "Andhra Pradesh / Telangana held-out"})
        prior[d["case_id"]] = prior_for(cat, pri)
    os.environ["DIGINYAYA_LLM_PROVIDER"] = "sarvam"
    eval_models.pin(use_llm=True)
    from app import llm
    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_h1.db")
    sr.setup_retrieval()
    from app import db
    db.init_db()
    os.environ["DIGINYAYA_USE_LLM"] = "1"
    ck = dd.Checkpoint(out / "chh2_checkpoint.jsonl")
    usage = dd.run_system("C", cases, lambda c: pb.decide(c, prior[c["case_id"]], False, True, ext, llm.generate_json), ck, 5, llm, log_every=50, retry_rounds=3)
    (out / "chh2_run.json").write_text(json.dumps({"cases": len(cases), "cost_inr_excl_gst": usage.get("cost_inr_excl_gst"), "predicted_category_share": dict(collections.Counter(pcat.values())),
                                                   "usage": {k: v for k, v in usage.items() if isinstance(v, (int, float, str))}}), encoding="utf-8")
    print(json.dumps({"cases": len(cases), "cost_inr_excl_gst": usage.get("cost_inr_excl_gst")}), flush=True)
    return 0


def cmd_bert(dirname: str) -> int:
    """Amendment 3: the frozen dev-trained InLegalBERT (scripts.paper1_supervised.bert_oof, registered settings, head 512 window, v2 extract capped as in dev, trained on the 3,563 dev contested rows as 'bert-contested')
    predicts the new contested cases. Implemented by calling bert_oof on dev rows (fold 0) plus the new rows (fold 1) with only_folds=[1]: it trains on fold 0 only and predicts fold 1. No outcome of the new set is used."""
    import scripts.paper1_supervised as ps
    from scripts.paper1_second_run import cap_text

    out = DATA / "paper1" / dirname
    newx = load_new_extracts(dirname)
    v = ps.view_rows("v1")
    train = [r for r in v if r["ending"] in ("decreed", "dismissed")]
    ids = sorted(newx)
    rows = train + [{"case_id": i, "y": False, "w": 1.0, "court": "new"} for i in ids]
    texts = [r["extract"] for r in train] + [cap_text(newx[i])[0] for i in ids]
    folds = np.array([0] * len(train) + [1] * len(ids))
    preds = ps.bert_oof(rows, texts, folds, log=lambda s: print(s, flush=True), only_folds=[1])
    res = {"settings": ps.BERT, "seed": ps.SEED, "model_sha256": ps.MODEL_SHA256, "train_rows": len(train), "predicted_rows": len(ids), "predictions": {i: bool(preds[i]["claimant_prevailed_ai"]) for i in ids}}
    (out / "bert_preds.json").write_text(json.dumps(res), encoding="utf-8")
    print(json.dumps({"train_rows": len(train), "predicted_rows": len(ids), "predicted_claimant_share": float(np.mean(list(res["predictions"].values())))}), flush=True)
    return 0


def dev_fits():
    """Everything fit on dev: canonical case-type model, and the fixed C+H2 threshold."""
    import scripts.paper1_d6 as d6
    import scripts.paper1_review_fixes as rf
    from scripts.paper1_bundle_posthoc import mcc1
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder

    v, _ctx = rf.load_view("v1")
    con = [r for r in v if r["ending"] in rf.an.CONTESTED]
    cats = np.array([[str(r.get("category"))] for r in con])
    y = np.array([r["y"] for r in con]).astype(int)
    w = np.array([r["w"] for r in con], dtype=float)
    enc = OneHotEncoder(handle_unknown="ignore").fit(cats)
    ct = LogisticRegression(class_weight="balanced", C=1.0, solver="liblinear").fit(enc.transform(cats), y, sample_weight=w)
    probs = d6.load_probs()
    reg = set(json.loads((d6.OUT / "registered_view_ids.json").read_text(encoding="utf-8")))
    ydev = {r["case_id"]: bool(r["y"]) for r in con}
    ids = sorted(i for i in d6.fully_contested_ids() if i in reg and i in probs and i in ydev)
    p = np.array([probs[i]["claimant_win_probability"] for i in ids])
    yy = np.array([ydev[i] for i in ids])
    best, thr = -2.0, 0.5
    for t in np.arange(0.05, 0.951, 0.01):
        m = mcc1(yy, p > t)
        if m > best + 1e-12:
            best, thr = m, float(t)
    return enc, ct, thr, {"dev_rows_for_threshold": len(ids), "dev_mcc_at_threshold": best, "threshold": thr, "dev_contested_rows_case_type": len(con)}


def cmd_score(dirname: str, label: str, dry: bool) -> int:
    import scripts.e1_delhi as e1
    import scripts.paper1_d6 as d6
    from scripts import paper1_district_dev as dd
    from scripts.paper1_bundle_posthoc import Boot, ci, mcc1

    out = DATA / "paper1" / dirname
    lock = out / "scored.lock"
    if lock.exists() and not dry:
        print(f"REFUSED: {lock} exists; the set is scored once (entry H1).")
        return 2
    L = {d["case_id"]: d for d in json.loads((out / "case_layers.json").read_text(encoding="utf-8"))}
    enc, ct, thr, dev_info = dev_fits()
    newx = load_new_extracts(dirname)
    pcat = predicted_categories(newx)                         # amendment 1: the dev categoriser's category from the v2 extract (a case without an extract gets the unknown category)
    judg = [d for d in L.values() if d.get("v1") in CONTESTED and d.get("doc_type") == "judgment" and d.get("y") is not None]
    fc = [d for d in judg if d.get("kept")]
    ck = dd.Checkpoint(out / "chh2_checkpoint.jsonl")
    got = {d["case_id"]: ck.get("C", d["case_id"]) for d in fc}
    ans = [d for d in fc if isinstance(got[d["case_id"]], dict) and got[d["case_id"]].get("claimant_win_probability") is not None]

    def case_type(rows):
        X = enc.transform(np.array([[str(pcat.get(d["case_id"], "?"))] for d in rows]))
        return ct.predict(X).astype(bool), ct.predict_proba(X)[:, 1]

    def within_set_case_type(rows):
        """Sensitivity: the same one-hot logistic regression fit WITHIN the new set (court-grouped 5-fold, seed 11) on the predicted category."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import OneHotEncoder

        yy = np.array([d["y"] for d in rows], bool)
        cc = np.array([[str(pcat.get(d["case_id"], "?"))] for d in rows])
        folds = e1.group_folds([d["complex"] for d in rows], yy)
        pr = np.zeros(len(rows), bool)
        for f in sorted(set(folds)):
            tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
            if len(set(yy[tr])) < 2 or len(te) == 0:
                continue
            e = OneHotEncoder(handle_unknown="ignore").fit(cc[tr])
            pr[te] = LogisticRegression(class_weight="balanced", C=1.0, solver="liblinear").fit(e.transform(cc[tr]), yy[tr]).predict(e.transform(cc[te]))
        return pr

    res = {"label": label, "dry": dry, "dev": dev_info, "threshold": thr, "dev_reference_fully_contested": DEV_FC_RESULT, "rows": {"contested": len(judg), "fully_contested": len(fc), "fully_contested_answered": len(ans)},
           "predicted_category_share_contested": {k: v / max(1, sum(1 for d in judg if d["case_id"] in pcat)) for k, v in collections.Counter(pcat[d["case_id"]] for d in judg if d["case_id"] in pcat).items()},
           "contested_with_v2_extract": sum(1 for d in judg if d["case_id"] in pcat)}
    # primary: C+H2 minus canonical case type on the fully contested answered rows
    if len(ans) >= 20:
        y = np.array([d["y"] for d in ans], bool)
        p = np.array([got[d["case_id"]]["claimant_win_probability"] for d in ans])
        courts = [d["complex"] for d in ans]
        pred = p > thr
        base, base_p = case_type(ans)
        bt = Boot(courts, reps=20000)
        b1, b0 = bt.mcc(y, pred), bt.mcc(y, base)
        a1, a0 = d6.boot_auc(y, p, courts), d6.boot_auc(y, base_p, courts)
        res["primary"] = {"rows": len(ans), "clusters": len(set(courts)), "claimant_rate": float(y.mean()), "c_h2_mcc": mcc1(y, pred), "c_h2_mcc_ci95": ci(b1), "case_type_mcc": mcc1(y, base), "case_type_mcc_ci95": ci(b0),
                          "difference": mcc1(y, pred) - mcc1(y, base), "difference_ci95": ci(b1 - b0), "c_h2_accuracy": float((pred == y).mean()), "always_claimant_accuracy": float(y.mean()),
                          "auroc_c_h2": float(d6.auc_weighted(y, p, np.ones(len(y)))), "auroc_c_h2_ci95": ci(a1), "auroc_case_type": float(d6.auc_weighted(y, base_p, np.ones(len(y)))), "auroc_case_type_ci95": ci(a0),
                          "auroc_difference_ci95": ci(a1 - a0), "answered_share_of_fully_contested": len(ans) / max(1, len(fc))}
    else:
        res["primary"] = {"not_scored": f"fewer than 20 answered fully contested rows ({len(ans)})"}
    # secondary: canonical case type on all contested rows
    if len(judg) >= 20:
        y = np.array([d["y"] for d in judg], bool)
        courts = [d["complex"] for d in judg]
        base, _ = case_type(judg)
        bt = Boot(courts, reps=20000)
        b0 = bt.mcc(y, base)
        res["case_type_all_contested"] = {"rows": len(judg), "clusters": len(set(courts)), "mcc": mcc1(y, base), "ci95": ci(b0), "always_claimant_accuracy": float(y.mean()), "accuracy": float((base == y).mean())}
    # sensitivity: case type fit within the new set on the predicted category
    res["sensitivity_within_set_case_type"] = {}
    for name, rows in (("all contested", [d for d in judg if d["case_id"] in pcat]), ("fully contested (answered)", ans)):
        if len(rows) >= 20:
            y = np.array([d["y"] for d in rows], bool)
            pr = within_set_case_type(rows)
            bt = Boot([d["complex"] for d in rows], reps=20000)
            res["sensitivity_within_set_case_type"][name] = {"rows": len(rows), "mcc": mcc1(y, pr), "ci95": ci(bt.mcc(y, pr))}
    # amendment 3: the frozen dev-trained InLegalBERT (predictions made before scoring by `bert`; no outcome used)
    bf = out / "bert_preds.json"
    res["inlegalbert"] = {}
    if bf.exists():
        bp = json.loads(bf.read_text(encoding="utf-8"))["predictions"]
        for name, rows in (("all contested", [d for d in judg if d["case_id"] in bp]), ("fully contested (answered)", [d for d in ans if d["case_id"] in bp])):
            if len(rows) >= 20:
                y = np.array([d["y"] for d in rows], bool)
                pr = np.array([bp[d["case_id"]] for d in rows], bool)
                base, _ = case_type(rows)
                bt = Boot([d["complex"] for d in rows], reps=20000)
                b1, b0 = bt.mcc(y, pr), bt.mcc(y, base)
                entry = {"rows": len(rows), "clusters": len({d["complex"] for d in rows}), "mcc": mcc1(y, pr), "ci95": ci(b1), "case_type_mcc": mcc1(y, base), "minus_case_type": mcc1(y, pr) - mcc1(y, base),
                         "minus_case_type_ci95": ci(b1 - b0), "accuracy": float((pr == y).mean()), "always_claimant_accuracy": float(y.mean()), "predicted_claimant_share": float(pr.mean())}
                if name.startswith("fully"):
                    pch = np.array([got[d["case_id"]]["claimant_win_probability"] > thr for d in rows], bool)
                    entry["minus_c_h2"] = mcc1(y, pr) - mcc1(y, pch)
                    entry["minus_c_h2_ci95"] = ci(b1 - bt.mcc(y, pch))
                res["inlegalbert"][name] = entry
    else:
        res["inlegalbert"] = {"not_scored": "bert_preds.json missing"}
    # descriptive: the rows that pass the frozen rule-based approximation of the dev admission gate (a SUBSET of this single scoring run; nothing is refit or rescored)
    gf = out / "gate_flags.json"
    res["gate_restricted"] = {}
    if gf.exists():
        gate = json.loads(gf.read_text(encoding="utf-8"))
        gok = lambda d: bool(gate.get(d["case_id"], {}).get("pass"))     # noqa: E731
        sub = [d for d in ans if gok(d)]
        if len(sub) >= 20:
            y = np.array([d["y"] for d in sub], bool)
            p = np.array([got[d["case_id"]]["claimant_win_probability"] for d in sub])
            pred = p > thr
            base, _ = case_type(sub)
            bt = Boot([d["complex"] for d in sub], reps=20000)
            b1, b0 = bt.mcc(y, pred), bt.mcc(y, base)
            res["gate_restricted"]["fully contested (answered), C+H2 minus case type"] = {"rows": len(sub), "of": len(ans), "clusters": len({d["complex"] for d in sub}), "c_h2_mcc": mcc1(y, pred), "c_h2_ci95": ci(b1),
                                                                                         "case_type_mcc": mcc1(y, base), "case_type_ci95": ci(b0), "difference": mcc1(y, pred) - mcc1(y, base), "difference_ci95": ci(b1 - b0), "claimant_rate": float(y.mean())}
        bfile = out / "bert_preds.json"
        if bfile.exists():
            bp = json.loads(bfile.read_text(encoding="utf-8"))["predictions"]
            for name, rows in (("all contested", [d for d in judg if gok(d) and d["case_id"] in bp]), ("fully contested (answered)", [d for d in ans if gok(d) and d["case_id"] in bp])):
                if len(rows) >= 20:
                    y = np.array([d["y"] for d in rows], bool)
                    pr = np.array([bp[d["case_id"]] for d in rows], bool)
                    base, _ = case_type(rows)
                    bt = Boot([d["complex"] for d in rows], reps=20000)
                    b1, b0 = bt.mcc(y, pr), bt.mcc(y, base)
                    res["gate_restricted"][f"{name}, InLegalBERT minus case type"] = {"rows": len(rows), "clusters": len({d["complex"] for d in rows}), "mcc": mcc1(y, pr), "ci95": ci(b1), "case_type_mcc": mcc1(y, base),
                                                                                       "difference": mcc1(y, pr) - mcc1(y, base), "difference_ci95": ci(b1 - b0)}
    # frozen E1 model rows (procedure-only and TF-IDF fit on dev; within-set sensitivity rows)
    e1.cmd_layers(dirname, label, "full")
    lay = json.loads((out / "layers.json").read_text(encoding="utf-8"))
    res["e1_rows"] = lay["models"]
    res["layers"] = lay["layers"]
    (out / ("score_dry.json" if dry else "score.json")).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pr = res["primary"]
    L2 = [f"# H1: held-out AP/Telangana replication set ({label}); scored once; every model fit on dev only", "",
          f"Rows: contested {res['rows']['contested']:,}; fully contested {res['rows']['fully_contested']:,}; fully contested with a parsed C+H2 answer {res['rows']['fully_contested_answered']:,}. Fixed C+H2 threshold from dev: {thr:.2f} (dev fully contested rows {dev_info['dev_rows_for_threshold']:,}, dev MCC at that threshold {dev_info['dev_mcc_at_threshold']:+.3f}).", ""]
    if "c_h2_mcc" in pr:
        L2 += [f"**Primary (C+H2 minus canonical case type, contested MCC, fully contested rows, court-cluster bootstrap over {pr['clusters']} courts):** C+H2 {pr['c_h2_mcc']:+.3f} ({pr['c_h2_mcc_ci95'][0]:+.3f} to {pr['c_h2_mcc_ci95'][1]:+.3f}); case type {pr['case_type_mcc']:+.3f} ({pr['case_type_mcc_ci95'][0]:+.3f} to {pr['case_type_mcc_ci95'][1]:+.3f}); difference {pr['difference']:+.3f} ({pr['difference_ci95'][0]:+.3f} to {pr['difference_ci95'][1]:+.3f}) on {pr['rows']:,} rows. Claimant rate {pc(pr['claimant_rate'])}; C+H2 accuracy {pc(pr['c_h2_accuracy'])} against always-claimant {pc(pr['always_claimant_accuracy'])}. AUROC C+H2 {pr['auroc_c_h2']:.3f} ({pr['auroc_c_h2_ci95'][0]:.3f} to {pr['auroc_c_h2_ci95'][1]:.3f}), case type {pr['auroc_case_type']:.3f}, paired difference interval {pr['auroc_difference_ci95'][0]:+.3f} to {pr['auroc_difference_ci95'][1]:+.3f}.", "",
               f"Dev reference (1,861 dev fully contested rows): C+H2 {DEV_FC_RESULT['c_h2_mcc']:+.3f}, case type {DEV_FC_RESULT['case_type_mcc']:+.3f}, difference {DEV_FC_RESULT['difference']:+.3f} ({DEV_FC_RESULT['difference_ci95'][0]:+.3f} to {DEV_FC_RESULT['difference_ci95'][1]:+.3f}).", ""]
    else:
        L2 += [f"Primary not scored: {pr['not_scored']}.", ""]
    if "case_type_all_contested" in res:
        c = res["case_type_all_contested"]
        L2 += [f"Canonical case type on all {c['rows']:,} contested rows ({c['clusters']} courts): MCC {c['mcc']:+.3f} ({c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f}); accuracy {pc(c['accuracy'])} against always-claimant {pc(c['always_claimant_accuracy'])}.", ""]
    L2 += [f"Case type for new cases = the canonical model (fit on dev) applied to the category predicted by the dev categoriser from the v2 extract (amendment 1); {res['contested_with_v2_extract']:,} of {res['rows']['contested']:,} contested rows have an extract. Predicted category share among contested rows: " + "; ".join(f"{k} {pc(v)}" for k, v in sorted(res["predicted_category_share_contested"].items(), key=lambda kv: -kv[1])) + ".", ""]
    for name, d in res["sensitivity_within_set_case_type"].items():
        L2.append(f"Sensitivity, case type fit within the set on the predicted category, {name}: {d['mcc']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}) on {d['rows']:,} rows.")
    L2.append("")
    if "not_scored" in res["inlegalbert"]:
        L2 += [f"InLegalBERT not scored: {res['inlegalbert']['not_scored']}.", ""]
    else:
        for name, d in res["inlegalbert"].items():
            tail = f"; minus C+H2 {d['minus_c_h2']:+.3f} ({d['minus_c_h2_ci95'][0]:+.3f} to {d['minus_c_h2_ci95'][1]:+.3f})" if "minus_c_h2" in d else ""
            L2.append(f"InLegalBERT (frozen, dev-trained on the dev contested rows, head 512 window, v2 extract), {name}: MCC {d['mcc']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}); minus case type {d['minus_case_type']:+.3f} ({d['minus_case_type_ci95'][0]:+.3f} to {d['minus_case_type_ci95'][1]:+.3f}){tail}; {d['rows']:,} rows, {d['clusters']} courts; accuracy {pc(d['accuracy'])} against always-claimant {pc(d['always_claimant_accuracy'])}; predicts claimant on {pc(d['predicted_claimant_share'])}.")
        L2.append("")
    for name, d in res["gate_restricted"].items():
        extra = f"; C+H2 {d['c_h2_mcc']:+.3f} ({d['c_h2_ci95'][0]:+.3f} to {d['c_h2_ci95'][1]:+.3f}); case type {d['case_type_mcc']:+.3f}" if "c_h2_mcc" in d else ""
        L2.append(f"DESCRIPTIVE, rows passing the rule-based approximation of the dev admission gate (G1 to G6, scripts/h1_gate.py), {name}: difference {d['difference']:+.3f} ({d['difference_ci95'][0]:+.3f} to {d['difference_ci95'][1]:+.3f}) on {d['rows']:,} rows, {d['clusters']} courts{extra}.")
    if res["gate_restricted"]:
        L2.append("")
    L2 += ["Secondary rows from the frozen E1 code (procedure-only and TF-IDF fit on dev; within-set court-grouped sensitivity rows):", "", "| model | subset | rows | contested MCC (95% CI) | clusters |", "|---|---|---|---|---|"]
    for k, d in res["e1_rows"].items():
        mname, sub = (k.rsplit(" | ", 1) + [""])[:2]
        L2.append(f"| {mname} | {sub} | {d['n']:,} | " + (f"{d['mcc']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}) | {d['clusters']} |" if "mcc" in d else f"not scored: {d['not_scored']} | |"))
    L2 += ["", "Case type here uses the categoriser's predicted category (amendment 1); the metadata-code row of E1 is degenerate because every new case carries the single code OS; layers, ending mix and base rates are in docs/paper/H1_TAGS.md. Descriptive and scored once; no tuning on this set."]
    (ROOT / "docs" / "paper" / ("H1_HELDOUT_APTS_DRY.md" if dry else "H1_HELDOUT_APTS.md")).write_text("\n".join(L2) + "\n", encoding="utf-8")
    if not dry:
        import time

        lock.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + " scored once; do not delete\n", encoding="utf-8")
    print("\n".join(L2))
    return 0


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--dry"]
    dry = "--dry" in sys.argv
    mode = a[0]
    d = a[1] if len(a) > 1 else "heldout_apts"
    lab = a[2] if len(a) > 2 else "H1 held-out AP Telangana"
    raise SystemExit(cmd_tag(d, lab) if mode == "tag" else cmd_chh2(d) if mode == "chh2" else cmd_bert(d) if mode == "bert" else cmd_score(d, lab, dry))
