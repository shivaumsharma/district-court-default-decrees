"""R12 (docs/paper/PREREGISTRATION.md, 27 Nov 2026): revision-v3 analyses. DEV rows and the stored H1 predictions only; CPU; no model call; no test-split id; nothing is re-scored (the H1 scored.lock is untouched, the same stored
predictions are re-summarised).

  python -X utf8 -m scripts.paper_v3_analyses          (from backend/)    Output: data_cache/paper1/review_fixes/paper_v3_analyses.json and docs/paper/PAPER_V3_ANALYSES.md

1. Every model minus case type (pre-decision categoriser, CT1) on the 1,861 dev fully contested rows: paired court-cluster bootstrap, two-sided p, Holm step-down over the family.
2. Non-superiority and TOST for C+H2 minus case type (declared margin 0.05 MCC; margins 0.03, 0.07 and 0.10 shown) on dev and on H1.
3. Non-debt subset (pre-decision category other than small_claims_debt_recovery), dev and H1.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import scripts.paper1_d6 as d6  # noqa: E402
import scripts.paper1_review_fixes as rf  # noqa: E402
from scripts import canonical as C  # noqa: E402
from scripts import paper1_bundle as pb  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402
from scripts.paper1_stress import _b, h2  # noqa: E402

sup, an, OUT, DATA = rf.sup, rf.an, rf.OUT, rf.DATA
ROOT = Path(__file__).resolve().parents[2]
REPS = 10000
MARGINS = (0.03, 0.05, 0.07, 0.10)
DECLARED = 0.05
DEBT = "small_claims_debt_recovery"


def pval(b: np.ndarray) -> float:
    """Two-sided bootstrap p for 'difference = 0' from the paired difference distribution (floor 1/reps)."""
    return float(max(2 * min(np.mean(b <= 0), np.mean(b >= 0)), 1.0 / len(b)))


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def diff_stats(b: np.ndarray, est: float) -> dict:
    """b: paired bootstrap differences (model minus case type)."""
    s = {"diff": est, "ci95": ci(b), "ci90": [float(np.percentile(b, 5)), float(np.percentile(b, 95))], "upper_one_sided_95": float(np.percentile(b, 95)), "upper_97_5": float(np.percentile(b, 97.5)), "p_two_sided": pval(b), "tost": {}}
    for m in MARGINS:
        s["tost"][str(m)] = {"p": float(max(np.mean(b <= -m), np.mean(b >= m))), "ci90_inside": bool(s["ci90"][0] > -m and s["ci90"][1] < m)}
    return s


def dev_part() -> dict:
    v, ctx = rf.load_view("v1")
    folds, desc, meta, raw = np.array(ctx["folds"]), ctx["desc"], ctx["meta"], ctx["raw"]
    idx = [i for i, r in enumerate(v) if r["ending"] in an.CONTESTED]
    con = [v[i] for i in idx]
    fcon = folds[idx]
    ids = [r["case_id"] for r in con]
    y = np.array([bool(r["y"]) for r in con])
    courts = np.array([r["court"] for r in con], dtype=object)
    t_con = [desc[i] for i in ids]
    fcj = json.loads((OUT / "fully_contested.json").read_text(encoding="utf-8"))["cases"]
    K = np.array([bool(fcj[i]["kept"]) for i in ids])
    assert K.sum() == 1861 and len(con) == 3563

    def vec(d):
        return np.array([_b(d[i]) for i in ids])

    ct = vec(sup.case_type_oof(con, fcon, category_source="pre_decision"))
    pc = sup.pre_decision_categories(con, fcon)
    cats = np.array([pc[i] for i in ids])
    models = {"TF-IDF + LR": vec(sup.tfidf_oof(con, t_con, fcon)), "procedure-only LR": vec(sup.procedure_only_oof(con, raw, fcon)), "metadata + length LR": vec(sup.metadata_length_oof(con, meta, desc, fcon)),
              "TF-IDF + case type (LLM category feature)": vec(rf.text_case_type_oof(con, t_con, fcon))}
    for nm, f in (("InLegalBERT, descriptions", "inlegalbert_description_v1_contested.json"), ("InLegalBERT, extracts", "inlegalbert_extract_v1_contested.json")):
        models[nm] = vec(json.loads((sup.OUT / f).read_text(encoding="utf-8"))["predictions"])
    probs = d6.load_probs()
    p = np.array([probs[i]["claimant_win_probability"] for i in ids])
    import scripts.paper1_district_dev as dd

    cases = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    rr = pb.folds_by_court(cases)
    court_pb = {c["case_id"]: pb.court_of(c) for c in cases}
    bfold = np.array([rr[court_pb[i]] for i in ids])
    C.check_folds([court_pb[i] for i in ids], list(bfold))
    ch_pred, _ = h2(p, y, bfold)
    models["C+H2, sarvam-105b"] = ch_pred
    import scripts.e3_eval as e3

    pos = {i: k for k, i in enumerate(ids)}
    partial = {}
    for tag, slug in (("Llama 3.1 8B, C+H2", "llama3.1_8b"), ("Qwen2.5 14B, C+H2", "qwen2.5_14b")):
        f = e3.E3 / f"out_{slug}.jsonl"
        got = {}
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                r = json.loads(x)
                pr = e3.parse(r.get("text"))
                if pr and r["key"] in pos:
                    got[r["key"]] = pr[0]
        rows = np.array(sorted(pos[k] for k in got))
        pred_, _ = h2(np.array([got[ids[k]] for k in rows]), y[rows], bfold[rows])
        full = np.zeros(len(ids), bool)
        full[rows] = pred_
        mask = np.zeros(len(ids), bool)
        mask[rows] = True
        models[tag] = full
        partial[tag] = mask

    def compare(mask: np.ndarray) -> dict:
        res = {}
        bt_cache = {}
        for nm, pr in models.items():
            m = mask & partial.get(nm, np.ones(len(ids), bool))
            if int(m.sum()) < 30:
                continue
            key = m.tobytes()
            if key not in bt_cache:
                bt_cache[key] = Boot(list(courts[m]), reps=REPS)
            bt = bt_cache[key]
            b1, b0 = bt.mcc(y[m], pr[m]), bt.mcc(y[m], ct[m])
            res[nm] = {"n": int(m.sum()), "clusters": len(set(courts[m])), "mcc": mcc1(y[m], pr[m]), "mcc_ci95": ci(b1), "case_type_mcc": mcc1(y[m], ct[m]), "case_type_ci95": ci(b0),
                       **diff_stats(b1 - b0, mcc1(y[m], pr[m]) - mcc1(y[m], ct[m]))}
        hp = holm({k: v["p_two_sided"] for k, v in res.items()})
        for k in res:
            res[k]["p_holm"] = hp[k]
        return res

    out = {"fully_contested": compare(K)}
    nd = K & (cats != DEBT)
    out["fully_contested_non_debt"] = compare(nd)
    out["category_counts_fully_contested"] = {c: {"n": int((K & (cats == c)).sum()), "claimant_rate": float(y[K & (cats == c)].mean())} for c in sorted(set(cats[K]))}
    out["non_debt_n"] = int(nd.sum())
    return out


def h1_part() -> dict:
    import scripts.heldout_apts_score as hs

    out = DATA / "paper1" / "heldout_apts"
    L = {d["case_id"]: d for d in json.loads((out / "case_layers.json").read_text(encoding="utf-8"))}
    enc, ct, thr, _ = hs.dev_fits()
    newx = hs.load_new_extracts("heldout_apts")
    pcat = hs.predicted_categories(newx)
    judg = [d for d in L.values() if d.get("v1") in hs.CONTESTED and d.get("doc_type") == "judgment" and d.get("y") is not None]
    fc = [d for d in judg if d.get("kept")]
    from scripts import paper1_district_dev as dd

    ck = dd.Checkpoint(out / "chh2_checkpoint.jsonl")
    got = {d["case_id"]: ck.get("C", d["case_id"]) for d in fc}
    ans = [d for d in fc if isinstance(got[d["case_id"]], dict) and got[d["case_id"]].get("claimant_win_probability") is not None]
    bp = json.loads((out / "bert_preds.json").read_text(encoding="utf-8"))["predictions"]

    def case_type(rows):
        X = enc.transform(np.array([[str(pcat.get(d["case_id"], "?"))] for d in rows]))
        return ct.predict(X).astype(bool)

    def go(rows, tag):
        y = np.array([d["y"] for d in rows], bool)
        courts = [d["complex"] for d in rows]
        bt = Boot(courts, reps=REPS)
        base = case_type(rows)
        b0 = bt.mcc(y, base)
        res = {}
        pch = np.array([got[d["case_id"]]["claimant_win_probability"] > thr for d in rows], bool)
        b1 = bt.mcc(y, pch)
        res["C+H2, sarvam-105b"] = {"n": len(rows), "clusters": len(set(courts)), "mcc": mcc1(y, pch), "mcc_ci95": ci(b1), "case_type_mcc": mcc1(y, base), "case_type_ci95": ci(b0), **diff_stats(b1 - b0, mcc1(y, pch) - mcc1(y, base))}
        sub = [i for i, d in enumerate(rows) if d["case_id"] in bp]
        if tag == "all":
            # A3 (30 Nov 2026): the headline InLegalBERT row must be scored on exactly the rows of the Sarvam and case-type rows; fail loudly if it is not
            from scripts.row_set_guard import assert_same_rows

            assert_same_rows({"Sarvam and case type rows": [d["case_id"] for d in rows], "InLegalBERT rows": [rows[i]["case_id"] for i in sub]}, context="H1 headline")
        if len(sub) >= 30:
            ysub = y[sub]
            pr = np.array([bp[rows[i]["case_id"]] for i in sub], bool)
            bt2 = Boot([courts[i] for i in sub], reps=REPS)
            c1, c0 = bt2.mcc(ysub, pr), bt2.mcc(ysub, base[sub])
            res["InLegalBERT, extracts"] = {"n": len(sub), "clusters": len({courts[i] for i in sub}), "mcc": mcc1(ysub, pr), "mcc_ci95": ci(c1), "case_type_mcc": mcc1(ysub, base[sub]), "case_type_ci95": ci(c0),
                                            **diff_stats(c1 - c0, mcc1(ysub, pr) - mcc1(ysub, base[sub]))}
        hp = holm({k: v["p_two_sided"] for k, v in res.items()})
        for k in res:
            res[k]["p_holm"] = hp[k]
        return res

    nd = [d for d in ans if str(pcat.get(d["case_id"])) != DEBT]
    cats = {c: {"n": sum(1 for d in ans if str(pcat.get(d["case_id"])) == c), "claimant_rate": float(np.mean([d["y"] for d in ans if str(pcat.get(d["case_id"])) == c]))} for c in sorted({str(pcat.get(d["case_id"])) for d in ans})}
    return {"fully_contested_answered": go(ans, "all"), "fully_contested_answered_non_debt": go(nd, "nd") if len(nd) >= 30 else {"not_scored": f"{len(nd)} rows"}, "category_counts": cats, "non_debt_n": len(nd), "threshold": thr}


def fmt(x):
    return f"{x:+.3f}"


def table(d: dict) -> list[str]:
    L = ["| model | n | MCC (95% CI) | case type MCC | model minus case type (95% CI) | 90% CI | one-sided 95% upper | p | Holm p | TOST p at 0.03 / 0.05 / 0.07 / 0.10 | 90% CI inside ±0.05 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in d.items():
        t = v["tost"]
        L.append(f"| {k} | {v['n']:,} | {fmt(v['mcc'])} ({fmt(v['mcc_ci95'][0])} to {fmt(v['mcc_ci95'][1])}) | {fmt(v['case_type_mcc'])} | {fmt(v['diff'])} ({fmt(v['ci95'][0])} to {fmt(v['ci95'][1])}) | {fmt(v['ci90'][0])} to {fmt(v['ci90'][1])} | {fmt(v['upper_one_sided_95'])} | {v['p_two_sided']:.4f} | {v['p_holm']:.4f} | "
                 + " / ".join(f"{t[str(m)]['p']:.3f}" for m in MARGINS) + f" | {'yes' if t[str(DECLARED)]['ci90_inside'] else 'no'} |")
    return L


def main() -> int:
    res = {"reps": REPS, "declared_margin": DECLARED, "margins": list(MARGINS), "dev": dev_part()}
    print("dev done", flush=True)
    res["h1"] = h1_part()
    (OUT / "paper_v3_analyses.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    L = ["# R12: revision-v3 analyses (dev fully contested rows and the stored H1 predictions; nothing re-scored)", "",
         f"Generated by `scripts/paper_v3_analyses.py` (registration entry R12). Court-cluster bootstrap, {REPS:,} replicates; case type = pre-decision categoriser (CT1); p = two-sided bootstrap p (floor {1 / REPS:.4f}); Holm over the models in the same table; TOST margins are MCC points, declared margin {DECLARED} (post hoc, disclosed).", "",
         "## Dev, fully contested rows", ""] + table(res["dev"]["fully_contested"]) + ["", "## Dev, fully contested, non-debt categories (n = " + str(res["dev"]["non_debt_n"]) + ")", ""] + table(res["dev"]["fully_contested_non_debt"])
    L += ["", "Category counts on the dev fully contested rows: " + "; ".join(f"{k} n={v['n']} claimant {100 * v['claimant_rate']:.1f}%" for k, v in res["dev"]["category_counts_fully_contested"].items()) + ".", "",
          "## H1, fully contested answered rows", ""] + table(res["h1"]["fully_contested_answered"])
    nd = res["h1"]["fully_contested_answered_non_debt"]
    L += ["", "## H1, fully contested answered, non-debt categories (n = " + str(res["h1"]["non_debt_n"]) + ")", ""] + (table(nd) if "not_scored" not in nd else [str(nd)])
    L += ["", "Category counts on the H1 answered fully contested rows: " + "; ".join(f"{k} n={v['n']} claimant {100 * v['claimant_rate']:.1f}%" for k, v in res["h1"]["category_counts"].items()) + "."]
    (ROOT / "docs" / "paper" / "PAPER_V3_ANALYSES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
