"""Paper-1 district DEV results table on the registered case set (prereg changelog 13-14 Nov 2026). No API call.

Case set: the lean rerun's population (contested under tag v1 or v2 with a cut-rule-v2 extract, plus the fixed-seed 2,000 ex parte sample), fact-free filter on,
winner task, inverse-probability weights for pooled numbers. Tag v1 is primary; v2 is the robustness view. Description input PRIMARY; v2 extractive input = registered
robustness condition. Local open models ran on the contested cases only (no default-case or pooled figure). Lenient parse primary for the local models, strict-only as
sensitivity. Intervals: percentile bootstrap resampling court clusters, 4,000 replicates. The v1-cut extractive run is reported separately as the unplanned positive control.

  python -m scripts.paper1_results_table --out data_cache/paper1/results/DEV_RESULTS_TABLE.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, ".")
from scripts import paper1_second_run_analyze as an  # noqa: E402
from scripts import paper1_stats as ps  # noqa: E402

DATA = an.DATA
ROWS = [("always_claimant", "Always claimant", "baseline"), ("ending_aware_rule", "Ending-aware rule", "baseline"), ("case_type_lr", "Case-type-only LR (supervised)", "baseline"),
        ("tfidf_lr", "TF-IDF + LR, description (supervised)", "baseline"),
        ("inlegalbert_description", "InLegalBERT fine-tuned, description (supervised)", "supervised"),
        ("inlegalbert_extract", "InLegalBERT fine-tuned, v2 extract (supervised)", "supervised"),
        ("procedure_only", "Procedure-only LR (supervised; H3)", "supervised"), ("retrieval_top1", "Retrieval-only top-1 (H4)", "baseline"),
        ("metadata_length", "Metadata + length LR (supervised; H5)", "supervised"),
        ("d_zs", "Sarvam zero-shot (description)", "llm_desc"),
        ("x_zs", "Sarvam zero-shot (v2 extract)", "llm_x"), ("x_zsr", "Sarvam zero-shot + retrieval (v2 extract)", "llm_x"),
        ("x_zsr_at_filing", "Sarvam zsr at filing (v2 extract; S2)", "llm_x_s2"),
        ("first_zsr (description)", "Sarvam zero-shot + retrieval (description, first run)", "llm_desc"),
        ("d_zsr_at_filing", "Sarvam zsr at filing (description; S2)", "llm_desc_s2"),
        ("d_pipeline_gate_off", "Pipeline, gate off (description)", "pipeline"),
        ("first_pipeline_gated (description)", "Pipeline, gated (description, first run)", "pipeline"),
        ("llama_x_zs", "Llama 3.1 8B zero-shot (v2 extract)", "local"), ("llama_x_zsr", "Llama 3.1 8B zero-shot + retrieval (v2 extract)", "local"),
        ("qwen_x_zs", "Qwen2.5 7B zero-shot (v2 extract)", "local"), ("qwen_x_zsr", "Qwen2.5 7B zero-shot + retrieval (v2 extract)", "local")]


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


SELECTION_ORDER = ["d_zs", "first_zsr (description)", "d_zsr_at_filing", "d_pipeline_gate_off"]  # amended 19 Nov (at filing added after dev results; disclosed)
X_SELECTION_ORDER = ["x_zs", "x_zsr", "x_zsr_at_filing"]  # robustness arm, same candidate set (19 Nov)


def build(rows: list[dict], rule: str, reps: int, descriptions: dict, raw_texts: dict, meta: dict) -> dict:
    """Supervised rows (16 Nov registration): case_type_lr and tfidf_lr refitted out-of-fold with court-grouped folds (paper1_supervised), replacing the
    ungrouped versions; InLegalBERT read from its run files, whose folds must equal these; the three Holm baselines with the same folds."""
    from scripts import paper1_supervised as sup

    v = an.view(rows, rule, True)
    folds = sup.fold_ids(v)
    ct = sup.case_type_oof(v, folds)
    tf = sup.tfidf_oof(v, [descriptions[r["case_id"]] for r in v], folds)
    extra = {"case_type_lr": ct, "tfidf_lr": tf, "procedure_only": sup.procedure_only_oof(v, raw_texts, folds),
             "metadata_length": sup.metadata_length_oof(v, meta, descriptions, folds)}
    if sup.RETRIEVAL_FILE.exists():
        rt = json.loads(sup.RETRIEVAL_FILE.read_text(encoding="utf-8"))["predictions"]
        extra["retrieval_top1"] = {r["case_id"]: rt[r["case_id"]] for r in v}
    for inp in ("description", "extract"):
        f = sup.OUT / f"inlegalbert_{inp}_{rule}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            assert all(d["folds"].get(r["case_id"]) == int(k) for r, k in zip(v, folds)), f"{f}: folds differ from the table's folds"
            extra[f"inlegalbert_{inp}"] = d["predictions"]
    for r in v:
        r["preds"] = {**r["preds"], **{k: p[r["case_id"]] for k, p in extra.items()}}
    con = [r for r in v if r["ending"] in an.CONTESTED]
    exp = [r for r in v if r["ending"] == "ex_parte_decreed"]
    y = [r["y"] for r in con]
    cl = [r["court"] for r in con]
    out = {"rule": rule, "n_contested": len(con), "n_ex_parte_rows": len(exp), "ex_parte_weighted": sum(r["w"] for r in exp), "pooled_weighted_n": sum(r["w"] for r in v),
           "contested_base_rate": sum(y) / len(y), "rows": {}, "strict_only": {}, "endpoint": {}}
    names = [k for k, _, _ in ROWS] + [k + "_strict_only" for k, _, g in ROWS if g == "local"]
    for k in names:
        if any(r["preds"].get(k) is None for r in con):
            if not all(r["preds"].get(k) is None for r in con):
                print(f"WARNING {k}: missing on {sum(1 for r in con if r['preds'].get(k) is None)} contested cases (counted as abstentions)")
            if all(r["preds"].get(k) is None for r in con):
                continue
        m = an.metrics(y, [r["preds"].get(k) for r in con])
        m["mcc_ci95"] = ps.clustered_mcc_diff(y, ps.wrong_if_missing(y, [r["preds"].get(k) for r in con]), [True] * len(y), cl, reps=reps)["ci95"]
        local = k.startswith(("llama", "qwen"))
        m["default_accuracy"] = None if local else an.metrics([r["y"] for r in exp], [r["preds"].get(k) for r in exp])["accuracy"]
        m["pooled_weighted_accuracy"] = None if local else an.metrics([r["y"] for r in v], [r["preds"].get(k) for r in v], [r["w"] for r in v])["accuracy"]
        (out["strict_only"] if k.endswith("_strict_only") else out["rows"])[k] = m
    # primary endpoint shape (dev): best registered LLM candidate minus the ending-aware rule, contested MCC, paired, court clusters
    ref = ps.wrong_if_missing(y, [r["preds"]["ending_aware_rule"] for r in con])
    arms = {"description (PRIMARY input)": SELECTION_ORDER, "v2 extract (robustness)": X_SELECTION_ORDER}
    for arm, cands in arms.items():
        cands = [c for c in cands if c in out["rows"]]
        # registered rule: highest contested MCC (to three decimals); ties go to the earlier (simpler) condition in the list
        best = max(cands, key=lambda c: (round(out["rows"][c]["mcc"], 3), -cands.index(c)))
        d = ps.clustered_mcc_diff(y, ps.wrong_if_missing(y, [r["preds"][best] for r in con]), ref, cl, reps=reps)
        out["endpoint"][arm] = {"best_llm": best, "candidates": {c: out["rows"][c]["mcc"] for c in cands}, **d}
    # EXPLORATORY (16 Nov registration, item d): at filing vs just before judgment on the same extract
    out["exploratory"] = {}
    for a_, b_ in (("x_zsr_at_filing", "x_zsr"), ("x_zsr_at_filing", "x_zs")):
        pa, pb = ps.wrong_if_missing(y, [r["preds"][a_] for r in con]), ps.wrong_if_missing(y, [r["preds"][b_] for r in con])
        d = ps.clustered_mcc_diff(y, pa, pb, cl, reps=reps)
        ra, rb = [p == t for p, t in zip(pa, y)], [p == t for p, t in zip(pb, y)]
        bb, cc = sum(1 for x, z in zip(ra, rb) if x and not z), sum(1 for x, z in zip(ra, rb) if z and not x)
        out["exploratory"][f"{a_} - {b_}"] = {**d, "a_right_b_wrong": bb, "b_right_a_wrong": cc, "mcnemar_p": ps.exact_mcnemar(bb, cc)}
    lv = sorted({r["court"] for r in con})
    out["clusters"] = len(lv)
    return out


def table(res: dict) -> list[str]:
    L = [f"Contested n = {res['n_contested']:,} (claimant base rate {pct(res['contested_base_rate'])}); ex parte rows {res['n_ex_parte_rows']:,} (weighted {res['ex_parte_weighted']:,.0f}); "
         f"pooled weighted n {res['pooled_weighted_n']:,.0f}; {res['clusters']:,} court clusters.", "",
         "| System | Contested accuracy | Balanced accuracy | MCC (95% CI, court clusters) | Coverage | Default-case accuracy | Pooled weighted accuracy |",
         "|---|---|---|---|---|---|---|"]
    for k, label, _ in ROWS:
        m = res["rows"].get(k)
        if not m:
            L.append(f"| {label} | not run | | | | | |")
            continue
        L.append(f"| {label} | {pct(m['accuracy'])} | {pct(m['balanced_accuracy'])} | {m['mcc']:+.3f} ({m['mcc_ci95'][0]:+.3f} to {m['mcc_ci95'][1]:+.3f}) | {pct(m['coverage'])} | "
                 f"{pct(m['default_accuracy'])} | {pct(m['pooled_weighted_accuracy'])} |")
    return L


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--second", default=str(DATA / "paper1/second_run_v2/predictions.json"))
    ap.add_argument("--positive-control", default=str(DATA / "paper1/second_run/analysis/second_run_analysis.json"))
    ap.add_argument("--out", default=str(DATA / "paper1/results/DEV_RESULTS_TABLE.md"))
    ap.add_argument("--reps", type=int, default=4000)
    a = ap.parse_args()
    os.environ.pop("SARVAM_API_KEY", None)
    os.environ["DIGINYAYA_USE_LLM"] = "0"
    rows, sec, missing_first, lens = an.load(Path(a.out).parent, Path(a.second))
    from scripts.procedural_cue_probe import load_raw

    want = {r["case_id"] for r in rows}
    allc = {c["case_id"]: c for c in json.loads((DATA / "eval_judgments_with_signals.json").read_text(encoding="utf-8")) if c.get("case_id") in want}
    desc = {k: c.get("case_description") or "" for k, c in allc.items()}
    raw = {k: load_raw(c) for k, c in allc.items()}
    fst = json.loads((DATA / "paper1/district_dev_prelim/predictions.json").read_text(encoding="utf-8"))
    meta = {c["case_id"]: {"state": c.get("state"), "year": c.get("year")} for c in fst["cases"]}
    dpath = DATA / "paper1/second_run_desc/predictions.json"            # description conditions d_* (16 Nov registration), same population
    if dpath.exists():
        dd_ = json.loads(dpath.read_text(encoding="utf-8"))
        idx = {c["case_id"]: i for i, c in enumerate(dd_["cases"])}
        assert set(idx) == want, "the description run's population differs from the registered case set"
        for r in rows:
            for k, preds in dd_["predictions"].items():
                r["preds"][k] = preds[idx[r["case_id"]]]
    res = {rule: build(rows, rule, a.reps, desc, raw, meta) for rule in ("v1", "v2")}
    pc = json.loads(Path(a.positive_control).read_text(encoding="utf-8")) if Path(a.positive_control).exists() else None
    L = ["# Paper 1, district DEV: results on the registered case set", "",
         "**DEV ONLY. Description input PRIMARY; cut-rule-v2 extractive input = registered robustness condition (coverage 76.4% on the section 5 denominator; leak audit "
         "pending). Ending tags: v1 PRIMARY, v2 robustness, both tag-based and pending validation (Sample A/R). Fact-free filter on.**", "",
         f"Case set: {sum(1 for r in rows if r['stratum'] == 'contested'):,} contested (tag v1 or v2) + {sum(1 for r in rows if r['stratum'] == 'ex_parte'):,} ex parte "
         f"(fixed seed), ex parte weight {sec['population']['ex_parte_ipw_weight']:.4f}; first-run predictions present for all but {missing_first}. "
         "A missing answer counts as the opposite of the real winner. Default-case accuracy = ex parte decreed stratum. Local open models ran on the contested cases only. "
         "Open models are not best-LLM candidates. The at-filing conditions were added to the best-LLM candidates on 19 Nov, after the dev results were seen (prereg amendment, disclosed); the selected dev MCC is optimistically biased.", "", "## Tag rule v1 (primary)", ""]
    L += table(res["v1"])
    for rule in ("v1", "v2"):
        L += ["", f"**Primary endpoint shape, tag {rule} (dev; best registered LLM minus the ending-aware rule, contested MCC, paired, court-cluster bootstrap, 4,000 replicates):**", ""]
        for arm, d in res[rule]["endpoint"].items():
            L.append(f"* {arm}: best LLM `{d['best_llm']}` (candidates {', '.join(f'{c} {v:+.3f}' for c, v in d['candidates'].items())}): "
                     f"MCC {d['mcc_a']:+.3f} vs {d['mcc_b']:+.3f}, difference **{d['diff']:+.3f} (95% CI {d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})**, bootstrap p {d['p_two_sided']:.4f}.")
    L += ["", "**EXPLORATORY (not in the Holm family; no claim rests on it): at filing vs just before judgment, same v2 extract, contested MCC, paired, court clusters:**", ""]
    for rule in ("v1", "v2"):
        for k, d in res[rule]["exploratory"].items():
            L.append(f"* tag {rule}, {k}: {d['mcc_a']:+.3f} vs {d['mcc_b']:+.3f}, difference {d['diff']:+.3f} (95% CI {d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}), "
                     f"bootstrap p {d['p_two_sided']:.4f}; right only with at filing {d['a_right_b_wrong']:,}, right only without {d['b_right_a_wrong']:,}, McNemar p {d['mcnemar_p']:.4f}.")
    L += ["", "The supervised rows (case-type LR, TF-IDF, InLegalBERT) are trained on dev labels (out-of-fold, court-grouped folds); the LLM rows are zero-shot. "
          "The comparison is supervised vs zero-shot, not like for like."]
    L += ["", "## Tag rule v2 (robustness)", ""] + table(res["v2"])
    L += ["", "## Local models: lenient parse (primary) vs strict only (sensitivity), contested, tag v1", "",
          "| Run | Lenient: accuracy / MCC | Strict only: accuracy / MCC | Replies parsed strict / lenient / none |", "|---|---|---|---|"]
    for k, label, g in ROWS:
        if g != "local" or k not in res["v1"]["rows"]:
            continue
        m, s = res["v1"]["rows"][k], res["v1"]["strict_only"].get(k + "_strict_only")
        c = lens.get(k, {})
        L.append(f"| {label} | {pct(m['accuracy'])} / {m['mcc']:+.3f} | {pct(s['accuracy']) if s else 'n/a'} / {s['mcc']:+.3f} | "
                 f"{c.get('strict', 0):,} / {c.get('lenient', 0):,} / {c.get('none', 0):,} |" if s else f"| {label} | {pct(m['accuracy'])} / {m['mcc']:+.3f} | n/a | {c} |")
    L += ["", "Parse counts are over the run's replies for the cases in the case set (all passes as run)."]
    if pc:
        v1 = next(v for v in pc["views"] if v["rule"] == "v1" and v["fact_free_filter"])
        L += ["", "## Unplanned positive control: the v1-cut extractive run (NOT a result)", "",
              "The 13 Nov extractive inputs leaked the court's reasoning (cut at 'In the result'; prereg 14 Nov item a). Its scores show the systems use outcome text when it is "
              f"present; they are not merits performance. Its own case set (4,471 contested + 2,000 ex parte), tag v1, filter on, contested n = {v1['n_contested']:,}:", ""]
        for k in ("x_zs", "x_zsr", "x_zsr_neutral", "x_zsr_at_filing", "x_pipeline_gate_off"):
            m = v1["contested"].get(k)
            if m:
                L.append(f"* {an.LABELS.get(k, k)} (v1 cut): contested accuracy {pct(m['accuracy'])}, MCC {m['mcc']:+.3f}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"views": res, "parse_counts": lens}, indent=1, default=str), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
