"""Analyse a Paper-1 dev run (output of scripts/paper1_hc_dev.py): every system with the same columns, paired tests with Holm correction, confidence calibration, subgroups.

Reads `predictions.json`; writes `analysis.json` next to it and a Markdown report; with --ledger it also appends the headline numbers to docs/paper/RESULTS_LEDGER.md.
PRIMARY basis (user's rule, 10 Nov 2026): accuracy and every derived metric are computed over ALL cases, and a case the system did not answer (escalated, LLM failed, no
parseable answer) counts as WRONG: it is entered as the opposite of the real winner, so it lowers accuracy, both recalls, balanced accuracy and MCC. Coverage (share answered) is
reported beside it. The answered-only accuracy is kept as a secondary column so the two can be compared. Paired tests use all cases with the same rule. Confidence metrics can only
use answered cases (an abstention has no confidence) and say so. Real winner = the court's own disposal field on confirmed records ("disposal-field label, pending validation").
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from scripts import paper1_metrics as pm  # noqa: E402
from scripts.reliability import auroc, auroc_ci  # noqa: E402

REFERENCE = "llm_pipeline_outcome_first"          # default; override with --reference (the district run has no outcome-first variant)
from scripts.winner_task import CONTESTED as _C  # noqa: E402
from scripts import winner_task as _wt  # noqa: E402

CONTESTED_ENDINGS = set(_C)
ORDER = ["always_claimant", "stratified_random", "ending_aware_rule", "tfidf_lr", "metadata_length", "procedure_only", "retrieval_top1", "rule_engine", "rule_engine_outcome_first",
         "llm_zero_shot", "llm_zero_shot_retrieval", "llm_pipeline_gate_off", "llm_pipeline", "llm_pipeline_outcome_first"]


def answers(preds: list[dict]) -> list[bool | None]:
    return [x.get("claimant_prevailed_ai") if isinstance(x.get("claimant_prevailed_ai"), bool) else None for x in preds]


def abstain_wrong(y: list[bool], p: list[bool | None]) -> list[bool]:
    """A missing answer is a wrong answer: entered as the opposite of the real winner."""
    return [(not t) if a is None else a for t, a in zip(y, p)]


def stratified_random_expectation(y: list[bool], draws: int = 1000, seed: int = 11) -> dict:
    """Mean metrics over many draws of a coin weighted by the dev base rate (one draw is noisy; the expectation is the fair baseline)."""
    import random

    rng, p = random.Random(seed), sum(y) / len(y)
    keys = ["accuracy", "balanced_accuracy", "mcc", "f1_claimant", "f1_respondent", "macro_f1", "claimant_recall", "respondent_recall"]
    acc = {k: [] for k in keys}
    for _ in range(draws):
        m = pm.metrics(y, [rng.random() < p for _ in y])
        for k in keys:
            if m[k] is not None:
                acc[k].append(m[k])
    return {k: (sum(v) / len(v) if v else None) for k, v in acc.items()}


def subset_data(data: dict, subsets) -> dict:
    """Analysis-time filters (combined with AND): 'contested' = ending tag decreed or dismissed; 'judged' = the case has a row in the v1 verdict file (the scripted engine's non-escalated
    cases; the `v1_judged` field written by paper1_district_dev). Predictions are filtered in step, so no system is re-run."""
    if not subsets:
        return data
    keep = list(range(len(data["cases"])))
    for sub in subsets:
        if sub == "contested":
            keep = [i for i in keep if data["cases"][i].get("ending") in CONTESTED_ENDINGS]
        elif sub == "winner_task":       # FINAL scope (scripts/winner_task.py): drops compromise, withdrawn, unknown and any case whose label is an LLM reading; dismissed_default is held out while the hand check is pending (winner_task.DISMISSED_DEFAULT_RULE)
            ids = {c["case_id"] for c in _wt.apply({"cases": [data["cases"][i] for i in keep], "predictions": {}})["cases"]}
            keep = [i for i in keep if data["cases"][i]["case_id"] in ids]
        elif sub == "judged":
            if any(c.get("v1_judged") is None for c in data["cases"]):
                raise SystemExit("--subset judged needs the v1_judged field, which is only written when the v1 verdict file existed at run time")
            keep = [i for i in keep if data["cases"][i]["v1_judged"]]
        else:
            raise ValueError(sub)
    out = {**data, "cases": [data["cases"][i] for i in keep], "predictions": {k: [v[i] for i in keep] for k, v in data["predictions"].items()}, "subset": "+".join(subsets)}
    if "winner_task" in subsets:                                        # the tag rule decides y where the tag fixes the winner (dismissed_default: respondent)
        out["cases"] = [{**c, "y": _wt.resolve(c)[0], "y_source": ("ending_tag_dismissed_default" if c.get("ending") == "dismissed_default" else c.get("y_source"))} for c in out["cases"]]
    return out


def analyse(data: dict, reference: str = REFERENCE) -> dict:
    cases = data["cases"]
    y_all = [c["y"] for c in cases]
    preds = {s: answers(v) for s, v in data["predictions"].items()}
    out: dict = {"n_cases": len(cases), "base_rate_claimant": sum(y_all) / len(y_all), "systems": {}, "paired_vs_reference": {}, "subgroups": {}, "confidence": {}}
    for s in ORDER:
        if s not in preds:
            continue
        p_all = abstain_wrong(y_all, preds[s])
        m = pm.metrics(y_all, p_all)
        idx = [i for i, p in enumerate(preds[s]) if p is not None]
        m["answered"], m["coverage"], m["abstained"] = len(idx), len(idx) / len(cases), len(cases) - len(idx)
        m["accuracy_ci95"] = pm.bootstrap_ci(y_all, p_all, "accuracy")
        m["balanced_accuracy_ci95"] = pm.bootstrap_ci(y_all, p_all, "balanced_accuracy")
        m["accuracy_minus_base_rate"] = (m["accuracy"] - m["base_rate_claimant"]) if m["accuracy"] is not None else None
        ans = pm.metrics([y_all[i] for i in idx], [preds[s][i] for i in idx]) if idx else {}
        m["answered_only"] = {"n": len(idx), "accuracy": ans.get("accuracy"), "balanced_accuracy": ans.get("balanced_accuracy"), "mcc": ans.get("mcc")}
        if s == "stratified_random":
            m["expectation_over_1000_draws"] = stratified_random_expectation(y_all)
        out["systems"][s] = m
    ref = preds.get(reference)
    if ref:
        pv, names = {}, []
        ref_all = abstain_wrong(y_all, ref)
        for s in ORDER:
            if s == reference or s not in preds:
                continue
            b = abstain_wrong(y_all, preds[s])
            mc = pm.paired_mcnemar(y_all, ref_all, b)
            d = pm.paired_diff_ci([x == t for x, t in zip(ref_all, y_all)], [x == t for x, t in zip(b, y_all)])
            out["paired_vs_reference"][s] = {"n_both": len(y_all), "reference_right_other_wrong": mc["a_right_b_wrong"], "reference_wrong_other_right": mc["a_wrong_b_right"],
                                             "mcnemar_p": mc["p"], "accuracy_diff_other_minus_reference": d["diff"], "diff_ci95": [d["lo"], d["hi"]]}
            pv[s] = mc["p"]
            names.append(s)
        for s, adj in pm.holm(pv).items():
            out["paired_vs_reference"][s]["holm_adjusted_p"] = adj
        out["paired_vs_reference"]["_family"] = {"reference": reference, "comparisons": len(pv), "correction": "Holm step-down on exact McNemar p-values"}
    # confidence of the pipeline systems against winner correctness
    for s in ("llm_pipeline", "llm_pipeline_outcome_first", "rule_engine", "rule_engine_outcome_first"):
        rows = [(x.get("confidence"), x["claimant_prevailed_ai"] == y_all[i]) for i, x in enumerate(data["predictions"].get(s, []))
                if isinstance(x.get("claimant_prevailed_ai"), bool) and x.get("confidence") is not None]
        if len(rows) >= 20:
            conf, corr = [r[0] for r in rows], [r[1] for r in rows]
            rc = pm.risk_coverage(conf, corr, points=20)
            out["confidence"][s] = {"n": len(rows), "accuracy": sum(corr) / len(corr), "auroc_vs_winner_correctness": auroc(conf, corr), "auroc_ci95": auroc_ci(conf, corr),
                                    "brier": pm.brier(conf, corr), "ece_10bins": pm.ece(conf, corr),
                                    "risk_at_coverage": {f"{r['coverage']:.2f}": round(r["risk"], 3) for r in rc if round(r["coverage"] * 20) % 5 == 0},
                                    "note": "the composite confidence is not a calibrated probability; Brier and ECE treat it as one only to quantify the mismatch"}
    # escalation breakdown and the three views of the pipeline (added 11 Nov 2026; see scripts/paper1_views.py)
    for s in ("llm_pipeline", "llm_pipeline_outcome_first"):
        if s in data["predictions"] and any(x.get("escalated") for x in data["predictions"][s]):
            from scripts import paper1_views as views

            zs = next((data["predictions"][z] for z in ("llm_zero_shot_retrieval", "llm_zero_shot") if z in data["predictions"]), None)
            out.setdefault("escalation", {})[s] = views.escalation_report(cases, data["predictions"][s])
            out.setdefault("three_views", {})[s] = views.three_views(y_all, data["predictions"][s], zs)
    # subgroups
    for s in ("llm_pipeline", "llm_pipeline_outcome_first", "llm_zero_shot_retrieval", "rule_engine_outcome_first", "ending_aware_rule", "always_claimant"):
        if s not in preds:
            continue
        pa = abstain_wrong(y_all, preds[s])
        rows = [{"y": y_all[i], "p": pa[i], "category": cases[i]["category"], "year": cases[i]["year"], "court": cases[i].get("court") or "Madras High Court (original side)",
                 "state": cases[i].get("state") or "Tamil Nadu", "ending": cases[i].get("ending") or "n/a", "respondent_appeared": str(cases[i]["respondent_appeared"])} for i in range(len(cases))]
        out["subgroups"][s] = {k: pm.subgroup_table(rows, k) for k in ("category", "year", "respondent_appeared", "ending", "court", "state")}
    return out


def fmt(v, pct=True):
    return "n/a" if v is None else (f"{100 * v:.1f}%" if pct else f"{v:.3f}")


def escalation_and_views_lines(a: dict) -> list[str]:
    L: list[str] = []
    for s, e in (a.get("escalation") or {}).items():
        ci = e["ci95"]
        L += ["", f"## Escalation of `{s}`: {e['escalated']:,} of {e['n']:,} cases ({fmt(e['rate'])}, 95% CI {fmt(ci[0])} to {fmt(ci[1])})", ""]
        cv = e["contested_vs_ex_parte"]
        if "rate" in cv["contested"] and "rate" in cv["ex_parte"]:
            c, x = cv["contested"], cv["ex_parte"]
            L += [f"**Contested endings (decreed or dismissed) vs ex parte decrees:** {fmt(c['rate'])} (n={c['n']:,}) against {fmt(x['rate'])} (n={x['n']:,}); difference {100 * cv['difference_contested_minus_ex_parte']:+.1f} pts, "
                  f"p = {cv['p_two_sided']:.4f}. " + ("**FLAG: contested cases escalate more than ex parte ones.**" if cv["flag"] else f"No flag ({cv['direction']})."), ""]
        for k, rows in e["by"].items():
            lab = {"verdict": "real winner (verdict)"}.get(k, k)
            L += [f"**by {lab}** (groups with n < 50 are descriptive only)", "", "| group | n | escalated | rate | 95% CI | note |", "|---|---|---|---|---|---|"]
            for r in rows:
                L.append(f"| {r['group']} | {r['n']:,} | {r['escalated']:,} | {fmt(r['rate'])} | {fmt(r['ci95'][0])} to {fmt(r['ci95'][1])} | {'descriptive only' if r['descriptive_only'] else ''} |")
            L.append("")
    for s, v in (a.get("three_views") or {}).items():
        v1, v2, v3 = v["all_cases_escalated_is_wrong"], v["answered_only"], v["vs_zero_shot_same_answered"]
        L += ["", f"## Three views of `{s}`", "",
              f"1. **All cases, escalated = wrong:** accuracy {fmt(v1['accuracy'])}, balanced {fmt(v1['balanced_accuracy'])}, MCC {fmt(v1['mcc'], False)}, coverage {fmt(v1['coverage'])} (n={v1['n']:,}); claimant base rate {fmt(v1['base_rate_claimant'])}.",
              f"2. **Answered cases only:** accuracy {fmt(v2['accuracy'])}" + (f" (95% CI {fmt(v2['accuracy_ci95'][0])} to {fmt(v2['accuracy_ci95'][1])})" if v2["accuracy_ci95"] else "")
              + f", balanced {fmt(v2['balanced_accuracy'])}, coverage {fmt(v2['coverage'])} ({v2['n_answered']:,} of {v2['n_total']:,}). Base rate among the ANSWERED cases {fmt(v2['base_rate_claimant_answered'])}, "
              f"so accuracy minus that base rate is {'n/a' if v2['accuracy_minus_answered_base_rate'] is None else format(100 * v2['accuracy_minus_answered_base_rate'], '+.1f') + ' pts'}; "
              f"base rate among the escalated cases {fmt(v2['base_rate_claimant_escalated'])}."]
        if "n" in v3:
            L += [f"3. **Against zero-shot on the same {v3['n']:,} answered cases:** pipeline {fmt(v3['pipeline_accuracy'])} vs zero-shot {fmt(v3['zero_shot_accuracy'])}; pipeline right and zero-shot wrong {v3['pipeline_right_zero_shot_wrong']:,}, "
                  f"the reverse {v3['pipeline_wrong_zero_shot_right']:,}; exact McNemar p = {v3['mcnemar_p']:.4f}; zero-shot minus pipeline {100 * v3['accuracy_diff_zero_shot_minus_pipeline']:+.1f} pts "
                  f"(95% CI {100 * v3['diff_ci95'][0]:+.1f} to {100 * v3['diff_ci95'][1]:+.1f})."]
            if "zero_shot_on_pipeline_escalated" in v3:
                z = v3["zero_shot_on_pipeline_escalated"]
                L += [f"   Zero-shot alone on the {z['n']:,} cases the pipeline escalated: accuracy {fmt(z['accuracy'])} (claimant base rate there {fmt(z['base_rate_claimant'])})."]
        else:
            L += [f"3. Against zero-shot: {v3.get('note', 'not available')}."]
    return L


def report(a: dict, data: dict) -> str:
    st = data["stamp"]
    L = [f"# Paper-1 dev run: {data['split']} (n={a['n_cases']}), {st['date']}", "",
         f"Models: pipeline `{st['pipeline_model']}`, judge `{st['judge_model']}`, provider {st['provider']}. Label: **{data['label']}**. Claimant-win base rate in this dev sample: **{fmt(a['base_rate_claimant'])}**.",
         "No test-split case was loaded. Intervals are 95% percentile bootstrap over cases.", "",
         "## Systems: ALL cases, no answer counts as wrong; coverage beside it", "", "| System | n | coverage | base rate | accuracy (all) | acc - base | balanced acc (95% CI) | MCC | F1 claimant | F1 respondent | claimant recall | respondent recall | accuracy, answered only |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, m in a["systems"].items():
        ci = m["balanced_accuracy_ci95"]
        L.append(f"| {s} | {m['n']} | {fmt(m['coverage'])} | {fmt(m['base_rate_claimant'])} | {fmt(m['accuracy'])} | {fmt(m['accuracy_minus_base_rate'])} | {fmt(m['balanced_accuracy'])}"
                 + (f" ({fmt(ci[0])} to {fmt(ci[1])})" if ci else "") + f" | {fmt(m['mcc'], False)} | {fmt(m['f1_claimant'], False)} | {fmt(m['f1_respondent'], False)} | {fmt(m['claimant_recall'])} | {fmt(m['respondent_recall'])} | {fmt(m['answered_only']['accuracy'])} (n={m['answered']}) |")
    if "stratified_random" in a["systems"] and "expectation_over_1000_draws" in a["systems"]["stratified_random"]:
        e = a["systems"]["stratified_random"]["expectation_over_1000_draws"]
        L += ["", f"Stratified random, mean over 1,000 draws: accuracy {fmt(e['accuracy'])}, balanced {fmt(e['balanced_accuracy'])}, MCC {fmt(e['mcc'], False)} (the single draw in the table is one sample)."]
    if data.get("split") == "hc_dev":
        L += ["", "**Note on the zero-shot rows (added 11 Nov 2026).** The zero-shot figures may include inflation from judgment-built inputs: on the leakage control, zero-shot without retrieval scored 67.2% with role-cut inputs against 73.2% on the same cases with the original inputs (`hc_dev_leakage.md`); the role cut was not run with retrieval."]
    L += escalation_and_views_lines(a)
    pv = a["paired_vs_reference"]
    if pv:
        fam = pv["_family"]
        L += ["", f"## Paired comparison with the reference `{fam['reference']}` ({fam['correction']}, {fam['comparisons']} comparisons)", "",
              "| System | n both | ref right, other wrong | ref wrong, other right | McNemar p | Holm p | accuracy diff (other - ref) | 95% CI |", "|---|---|---|---|---|---|---|---|"]
        for s, r in pv.items():
            if s == "_family":
                continue
            L.append(f"| {s} | {r['n_both']} | {r['reference_right_other_wrong']} | {r['reference_wrong_other_right']} | {r['mcnemar_p']:.4f} | {r['holm_adjusted_p']:.4f} | {100 * r['accuracy_diff_other_minus_reference']:+.1f} pts | {100 * r['diff_ci95'][0]:+.1f} to {100 * r['diff_ci95'][1]:+.1f} |")
    if a["confidence"]:
        L += ["", "## Confidence against winner correctness (answered cases only: an abstention has no confidence)", "", "| System | n | accuracy | AUROC (95% CI) | Brier | ECE | risk at 25% / 50% / 75% / 100% coverage |", "|---|---|---|---|---|---|---|"]
        for s, c in a["confidence"].items():
            r = c["risk_at_coverage"]
            L.append(f"| {s} | {c['n']} | {fmt(c['accuracy'])} | {fmt(c['auroc_vs_winner_correctness'], False)} ({fmt(c['auroc_ci95'][0], False)} to {fmt(c['auroc_ci95'][1], False)}) | {fmt(c['brier'], False)} | {fmt(c['ece_10bins'], False)} | "
                     f"{r.get('0.25')} / {r.get('0.50')} / {r.get('0.75')} / {r.get('1.00')} |")
    for s, groups in a["subgroups"].items():
        if s not in ("llm_pipeline", "llm_pipeline_outcome_first", "llm_zero_shot_retrieval", "ending_aware_rule"):
            continue
        L += ["", f"## Subgroups: {s} (groups with n < 50 are descriptive only)", ""]
        for k, rows in groups.items():
            L += [f"**by {k}**", "", "| group | n | base rate | accuracy | balanced acc | MCC | note |", "|---|---|---|---|---|---|---|"]
            for r in rows:
                L.append(f"| {r[k]} | {r['n']} | {fmt(r['base_rate_claimant'])} | {fmt(r['accuracy'])} | {fmt(r['balanced_accuracy'])} | {fmt(r['mcc'], False)} | {'descriptive only' if r['descriptive_only'] else ''} |")
            L.append("")
    L += ["## Cost and time (this run)", "", "| Phase | cases | LLM calls | tokens | wall seconds | cost, Rs excl. GST (this invocation) |", "|---|---|---|---|---|---|"]
    for k, u in data["usage"].items():
        L.append(f"| {k} | {u['cases']} | {u['calls']} | {u['total_tokens']:,} | {u['seconds']} | {'n/a' if u.get('cost_inr_excl_gst') is None else format(u['cost_inr_excl_gst'], '.2f')} |")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="data_cache/paper1/hc_dev_pilot")
    ap.add_argument("--report", default="../docs/paper/results/hc_dev_pilot.md")
    ap.add_argument("--ledger", action="store_true")
    ap.add_argument("--reference", default=REFERENCE)
    ap.add_argument("--subset", action="extend", nargs="+", choices=["contested", "judged", "winner_task"], default=None, help="repeat the flag or list several: --subset judged --subset contested == --subset judged contested")
    a = ap.parse_args()
    data = json.loads((Path(a.run) / "predictions.json").read_text(encoding="utf-8"))
    data = subset_data(data, a.subset)
    res = analyse(data, a.reference)
    (Path(a.run) / "analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(report(res, data), encoding="utf-8")
    print(report(res, data))
    if a.ledger:
        from scripts.results_ledger import record

        st, inp = data["stamp"], f"{a.run}/predictions.json"
        models = f"pipeline={st['pipeline_model']}; judge={st['judge_model']}"
        record("HC dev pilot: n cases / claimant base rate", f"{res['n_cases']} / {fmt(res['base_rate_claimant'])}", "scripts/paper1_hc_dev.py", inp, models, "disposal-field label, pending validation; dev split only")
        for s, m in res["systems"].items():
            ci = m["balanced_accuracy_ci95"]
            record(f"{s}: accuracy (ALL cases, no answer = wrong) | balanced acc | MCC | coverage | answered-only accuracy",
                   f"{fmt(m['accuracy'])} | {fmt(m['balanced_accuracy'])}" + (f" ({fmt(ci[0])}-{fmt(ci[1])})" if ci else "") + f" | {fmt(m['mcc'], False)} | {fmt(m['coverage'])} (n={m['answered']}/{m['n']}) | {fmt(m['answered_only']['accuracy'])}",
                   "scripts/paper1_analyze.py", inp, models if "llm" in s else ("none (scripted rule-based)" if "rule_engine" in s else "none"),
                   "supersedes the answered-only rows of the first analysis; disposal-field label, pending validation; ending-aware rule uses the unvalidated respondent-appearance extractor")
        for s, c in res["confidence"].items():
            record(f"{s}: confidence AUROC | Brier | ECE (vs winner correctness)", f"{fmt(c['auroc_vs_winner_correctness'], False)} | {fmt(c['brier'], False)} | {fmt(c['ece_10bins'], False)} (n={c['n']})",
                   "scripts/paper1_analyze.py", inp, models if "llm" in s else "none (scripted)", "composite confidence; not a calibrated probability")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
