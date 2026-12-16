"""One script that produces every number, table and figure the paper uses. Nothing in the paper is typed by hand: the LaTeX reads `paper/generated/numbers.tex` (macros), `tables/*.tex` and `figures/*`.

Inputs (all produced by other scripts; this script never calls a model and never touches the test split):
  --district-run   data_cache/paper1/district_dev      predictions.json from scripts.paper1_district_dev  (absent -> every district macro is a visible [pending] placeholder)
  --hc-run         data_cache/paper1/hc_dev_pilot      predictions.json from scripts.paper1_hc_dev
  --flip           data_cache/paper1/flip_rate.json    from scripts.flip_rate
  --leak           hc_dev_leakage (decision cut + positive control + amount mask), hc_dev_leakage_role, hc_dev_leakage_gen2   analysis.json from scripts.paper1_leakage_hc
Views (each gets its own macro prefix, tables and figures):
  HcAll    High Court dev pilot, all cases, abstention counted as wrong, coverage beside it
  DistAll  district dev run, all dev cases
  DistCon  the same predictions restricted at analysis time to contested cases (ending tag decreed or dismissed)
  DistJud  the same predictions restricted to the v1-judged ids (comparison view only)
Outputs (default ../paper/generated/): numbers.tex, numbers.json, results.md, manifest.json (sha256 of every input, commit, date), tables/*.tex, figures/*.pdf and *.png.

Conventions: accuracy and every derived metric are over ALL cases of the view with no answer counted wrong; coverage is shown beside it. Percentages are rounded to one decimal, MCC and AUROC to three.
Macro names are letters only: \\Num<View><System><Metric>, e.g. \\NumDistAllLlmPipelineAcc.

Run (from backend/):  python -m scripts.make_paper_results
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, ".")
from scripts import paper1_analyze as an  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data_cache" / "paper1"
OUT_DEFAULT = ROOT.parent / "research" / "paper" / "generated"
PENDING = r"\textbf{[pending]}"

APPENDIX_SYSTEMS = ["rule_engine", "rule_engine_outcome_first"]          # the scripted rule engine is reported in an appendix table, not in the main tables
DIST_SYSTEMS = ["always_claimant", "stratified_random", "ending_aware_rule", "tfidf_lr", "metadata_length", "procedure_only", "retrieval_top1", "inlegalbert_ft", "open_model_zero_shot", "llm_zero_shot",
                "llm_zero_shot_retrieval", "llm_pipeline_gate_off", "llm_pipeline", "rule_engine"]
HC_SYSTEMS = ["always_claimant", "stratified_random", "ending_aware_rule", "tfidf_lr", "metadata_length", "procedure_only", "retrieval_top1", "llm_zero_shot", "llm_zero_shot_retrieval",
              "llm_pipeline_gate_off", "llm_pipeline", "llm_pipeline_outcome_first", "rule_engine", "rule_engine_outcome_first"]
SYSTEM_LABEL = {"always_claimant": "Always-claimant", "stratified_random": "Stratified random", "ending_aware_rule": "Ending-aware rule$^\\dagger$", "tfidf_lr": "TF-IDF + LR",
                "metadata_length": "Metadata + length", "procedure_only": "Procedure-only model", "retrieval_top1": "Retrieval-only (top-1)",
                "rule_engine": "Scripted rule engine", "rule_engine_outcome_first": "Scripted engine, outcome-first$^\\dagger$", "llm_zero_shot": "LLM zero-shot",
                "llm_zero_shot_retrieval": "LLM zero-shot + retrieval", "inlegalbert_ft": "InLegalBERT (fine-tuned)", "open_model_zero_shot": "Open-weights zero-shot",
                "llm_pipeline_gate_off": "System D, gate off (primary)", "llm_pipeline": "System D, gated (selective)", "llm_pipeline_outcome_first": "System D, outcome-first$^\\dagger$"}
GROUPS = ["ex parte decree", "contested (decreed or dismissed)", "dismissed for default", "ended without a merits decision", "unknown", "untagged"]
GROUP_KEY = {"ex parte decree": "ExParte", "contested (decreed or dismissed)": "Contested", "dismissed for default": "DismissedDefault", "ended without a merits decision": "NoMerits", "unknown": "Unknown", "untagged": "Untagged"}
GROUP_LABEL = {"ex parte decree": "Ex parte decree", "contested (decreed or dismissed)": "Contested (decreed or dismissed)",
               "dismissed for default": "Dismissed for default (on hold)", "ended without a merits decision": "Ended without a merits decision", "unknown": "Unknown", "untagged": "Untagged"}


# ---------------------------------------------------------------- formatting
_DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def camel(s: str) -> str:
    """CamelCase for macro names; TeX macro names must be letters only, so digits are spelled (top1 -> TopOne)."""
    s = "".join(_DIGITS.get(c, c) if c.isdigit() else c for c in s)
    return "".join(w[:1].upper() + w[1:] for w in "".join(c if c.isalnum() else " " for c in s).split())


def pct(x) -> str:
    return PENDING if x is None else f"{100 * x:.1f}\\%"


def num3(x) -> str:
    return PENDING if x is None else f"{x:.3f}".replace("-", "$-$")


def pts(x) -> str:
    return PENDING if x is None else (f"{100 * x:+.1f}".replace("+", "$+$").replace("-", "$-$"))


def pval(p) -> str:
    return PENDING if p is None else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def intg(n) -> str:
    return PENDING if n is None else f"{n:,}".replace(",", "{,}")


def rupees(x) -> str:
    return PENDING if x is None else f"{x:,.2f}".replace(",", "{,}")


def md(x, kind="pct") -> str:
    return "n/a" if x is None else (f"{100 * x:.1f}%" if kind == "pct" else f"{x:.3f}")


class Macros:
    def __init__(self) -> None:
        self.items: dict[str, str] = {}
        self.raw: dict[str, object] = {}

    def add(self, name: str, tex: str, raw=None) -> None:
        assert name.isalpha(), name
        self.items["Num" + name] = tex
        self.raw["Num" + name] = raw

    def tex(self) -> str:
        head = "% GENERATED by backend/scripts/make_paper_results.py. Do not edit: rerun the script.\n"
        return head + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(self.items.items()))


def commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    except Exception:
        return "unknown"


def sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else None


# ---------------------------------------------------------------- analysis of one view
def exparte_flag(case: dict, key: str) -> bool | None:
    if key == "ending":
        return None if case.get("ending") is None else case["ending"] == "ex_parte_decreed"
    if key == "respondent_appeared":
        return None if case.get("respondent_appeared") is None else case["respondent_appeared"] is False
    return None


def decomposition(data: dict, system: str, key: str) -> dict | None:
    """Share of cases and share of CORRECT answers (abstention wrong) coming from the ex parte / respondent-absent group."""
    cases, preds = data["cases"], data["predictions"].get(system)
    if preds is None:
        return None
    flags = [exparte_flag(c, key) for c in cases]
    if all(f is None for f in flags):
        return None
    correct = [(p.get("claimant_prevailed_ai") is not None and isinstance(p.get("claimant_prevailed_ai"), bool) and p["claimant_prevailed_ai"] == c["y"]) for c, p in zip(cases, preds)]
    n, k = len(cases), sum(1 for f in flags if f)
    tc, kc = sum(correct), sum(1 for f, ok in zip(flags, correct) if f and ok)
    ex = [i for i, f in enumerate(flags) if f]
    rest = [i for i, f in enumerate(flags) if f is False]
    acc = lambda idx: (sum(correct[i] for i in idx) / len(idx)) if idx else None  # noqa: E731
    return {"n": n, "group_n": k, "share_of_cases": k / n, "correct": tc, "group_correct": kc, "share_of_correct": kc / tc if tc else None,
            "accuracy_group": acc(ex), "accuracy_rest": acc(rest), "group_base_rate": (sum(cases[i]["y"] for i in ex) / len(ex)) if ex else None}


def mix_decomp(data: dict, system: str, key: str) -> dict | None:
    """Default share d and accuracy inside the default and the non-default (contested) strata of ONE system on ONE dataset: pooled = d x A_default + (1 - d) x A_contested, over the cases whose
    default flag is known (abstention counts as wrong). Used ONLY to compare datasets (district vs High Court vs published benchmarks). There is no between-system decomposition and no
    standardisation to a fixed default mix: systems are compared on the contested cases (registered primary endpoint)."""
    cases, preds = data["cases"], data["predictions"].get(system)
    if preds is None:
        return None
    rows = [(exparte_flag(c, key), isinstance(p.get("claimant_prevailed_ai"), bool) and p["claimant_prevailed_ai"] == c["y"]) for c, p in zip(cases, preds)]
    rows = [(f, ok) for f, ok in rows if f is not None]
    dflt, con = [ok for f, ok in rows if f], [ok for f, ok in rows if not f]
    if not dflt or not con:
        return None
    n = len(rows)
    d, a_d, a_c = len(dflt) / n, sum(dflt) / len(dflt), sum(con) / len(con)
    pooled = sum(ok for _, ok in rows) / n
    assert abs(pooled - (d * a_d + (1 - d) * a_c)) < 1e-9, (pooled, d, a_d, a_c)
    return {"n": n, "default_n": len(dflt), "contested_n": len(con), "d": d, "acc_default": a_d, "acc_contested": a_c, "pooled": pooled}


def kitagawa(m1: dict, m2: dict) -> dict:
    """Exact split of the pooled-accuracy difference between two DATASETS (2 minus 1) into a case-mix part and a within-stratum part (symmetric Kitagawa form):
        mix = (d2 - d1) x (mean(A_def) - mean(A_con));  within = mean(d) x (A_def2 - A_def1) + (1 - mean(d)) x (A_con2 - A_con1);  mix + within = pooled2 - pooled1 exactly.
    A pooled number from another court, split or paper differs partly because its default share differs; this separates that part."""
    dbar = (m1["d"] + m2["d"]) / 2
    mix = (m2["d"] - m1["d"]) * ((m1["acc_default"] + m2["acc_default"]) / 2 - (m1["acc_contested"] + m2["acc_contested"]) / 2)
    within = dbar * (m2["acc_default"] - m1["acc_default"]) + (1 - dbar) * (m2["acc_contested"] - m1["acc_contested"])
    total = m2["pooled"] - m1["pooled"]
    assert abs(mix + within - total) < 1e-9, (mix, within, total)
    return {"total": total, "mix": mix, "within": within, "within_default": dbar * (m2["acc_default"] - m1["acc_default"]), "within_contested": (1 - dbar) * (m2["acc_contested"] - m1["acc_contested"])}


def published_benchmarks(path: Path) -> dict[str, dict]:
    """Optional file of published figures: {"name": {"d": default share, "acc_default": ..., "acc_contested": ...}} (fractions). pooled is computed from them."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: {**v, "pooled": v["d"] * v["acc_default"] + (1 - v["d"]) * v["acc_contested"]} for k, v in raw.items() if all(x in v for x in ("d", "acc_default", "acc_contested"))}


def dataset_split_macros(M: Macros, out: Path, datasets: dict[str, dict | None], system: str) -> None:
    """Case-mix versus within-stratum split of the pooled difference for each ordered pair of DATASETS (name -> mix_decomp result or None) for one system.
    Macros Split<A>To<B>{Total,Mix,Within}; table split_datasets.tex."""
    names = list(datasets)
    rows = []
    for ia, a in enumerate(names):
        for b in names[ia + 1:]:
            P = f"Split{a}To{b}"
            if datasets[a] and datasets[b]:
                k = kitagawa(datasets[a], datasets[b])
                rows.append((a, b, k))
                for kk, v in (("Total", k["total"]), ("Mix", k["mix"]), ("Within", k["within"])):
                    M.add(P + kk, pts(v), v)
            else:
                for kk in ("Total", "Mix", "Within"):
                    M.add(P + kk, PENDING)
    if rows:
        tex_table(out / "tables" / "split_datasets.tex", f"Difference in pooled accuracy between datasets for {SYSTEM_LABEL.get(system, system)}, split exactly into a case-mix part (different default share) and a within-stratum part. Points.",
                  "tab:splitdatasets", ["From", "To", "Total", "Case mix", "Within"], [[a, b, pts(k["total"]), pts(k["mix"]), pts(k["within"])] for a, b, k in rows], "llrrr")
    else:
        pending_table(out / "tables" / "split_datasets.tex", "Case-mix versus within-stratum split between datasets", "tab:splitdatasets")


def group_rows(data: dict, system: str, an_mod=an) -> list[dict]:
    from scripts.accuracy_by_disposal import group_of

    y = [c["y"] for c in data["cases"]]
    pa = an_mod.abstain_wrong(y, an_mod.answers(data["predictions"][system]))
    rows = [{"y": yy, "p": pp, "group": group_of(c.get("ending"))} for yy, pp, c in zip(y, pa, data["cases"])]
    return an_mod.pm.subgroup_table(rows, "group")


def analyse_view(data: dict, reference: str) -> dict:
    res = an.analyse(data, reference)
    return res


def view_macros(M: Macros, view: str, data: dict, res: dict, systems: list[str], reference: str, decomp_key: str | None) -> None:
    M.add(view + "N", intg(res["n_cases"]), res["n_cases"])
    M.add(view + "BaseRate", pct(res["base_rate_claimant"]), res["base_rate_claimant"])
    for s in systems:
        m = res["systems"].get(s)
        if m is None:
            continue
        P = view + camel(s)
        ci, aci = m.get("balanced_accuracy_ci95"), m.get("accuracy_ci95")
        for k, v, f in (("Acc", m["accuracy"], pct), ("Cov", m["coverage"], pct), ("BalAcc", m["balanced_accuracy"], pct), ("Mcc", m["mcc"], num3), ("FOneC", m["f1_claimant"], num3),
                        ("FOneR", m["f1_respondent"], num3), ("RecC", m["claimant_recall"], pct), ("RecR", m["respondent_recall"], pct), ("AnsAcc", m["answered_only"]["accuracy"], pct),
                        ("AccMinusBase", m["accuracy_minus_base_rate"], pts)):
            M.add(P + k, f(v), v)
        M.add(P + "Answered", intg(m["answered"]), m["answered"])
        M.add(P + "Abstained", intg(m["abstained"]), m["abstained"])
        if ci:
            M.add(P + "BalAccLo", pct(ci[0]), ci[0])
            M.add(P + "BalAccHi", pct(ci[1]), ci[1])
        if aci:
            M.add(P + "AccLo", pct(aci[0]), aci[0])
            M.add(P + "AccHi", pct(aci[1]), aci[1])
        pr = res["paired_vs_reference"].get(s)
        if pr:
            M.add(P + "PairedDiff", pts(pr["accuracy_diff_other_minus_reference"]), pr["accuracy_diff_other_minus_reference"])
            M.add(P + "PairedLo", pts(pr["diff_ci95"][0]), pr["diff_ci95"][0])
            M.add(P + "PairedHi", pts(pr["diff_ci95"][1]), pr["diff_ci95"][1])
            M.add(P + "McNemarP", pval(pr["mcnemar_p"]), pr["mcnemar_p"])
            M.add(P + "HolmP", pval(pr["holm_adjusted_p"]), pr["holm_adjusted_p"])
        c = res["confidence"].get(s)
        if c:
            M.add(P + "Auroc", num3(c["auroc_vs_winner_correctness"]), c["auroc_vs_winner_correctness"])
            M.add(P + "AurocLo", num3(c["auroc_ci95"][0]), c["auroc_ci95"][0])
            M.add(P + "AurocHi", num3(c["auroc_ci95"][1]), c["auroc_ci95"][1])
            M.add(P + "Brier", num3(c["brier"]), c["brier"])
            M.add(P + "Ece", num3(c["ece_10bins"]), c["ece_10bins"])
        if decomp_key:
            d = decomposition(data, s, decomp_key)
            if d:
                M.add(P + "ExParteShareCases", pct(d["share_of_cases"]), d["share_of_cases"])
                M.add(P + "ExParteShareCorrect", pct(d["share_of_correct"]), d["share_of_correct"])
                M.add(P + "ExParteAcc", pct(d["accuracy_group"]), d["accuracy_group"])
                M.add(P + "OtherAcc", pct(d["accuracy_rest"]), d["accuracy_rest"])
    u = data.get("usage") or {}
    tot = 0.0
    for s, x in u.items():
        c = x.get("cost_inr_excl_gst")
        if c is None and x.get("prompt_tokens") is not None:
            from scripts import eval_models

            c = eval_models.cost_inr(x["prompt_tokens"], x["completion_tokens"], (data.get("stamp") or {}).get("pipeline_model"))
        if c is not None:
            M.add(view + camel(s) + "CostInr", rupees(c), c)
            tot += c
    if u:
        M.add(view + "TotalCostInr", rupees(tot), tot)


def placeholder_macros(M: Macros, view: str, systems: list[str]) -> None:
    for k in ("N", "BaseRate"):
        M.add(view + k, PENDING)
    for s in systems:
        for k in ("Acc", "Cov", "BalAcc", "Mcc", "FOneC", "FOneR", "RecC", "RecR", "AnsAcc", "AccMinusBase", "Answered", "Abstained", "BalAccLo", "BalAccHi", "AccLo", "AccHi", "PairedDiff",
                  "PairedLo", "PairedHi", "McNemarP", "HolmP", "Auroc", "AurocLo", "AurocHi", "Brier", "Ece", "ExParteShareCases", "ExParteShareCorrect", "ExParteAcc", "OtherAcc", "CostInr"):
            M.add(view + camel(s) + k, PENDING)
    M.add(view + "TotalCostInr", PENDING)
    for g in GROUPS:
        for k in ("N", "Share", "BaseRate", "Acc", "BalAcc", "Mcc"):
            M.add(view + GROUP_KEY[g] + k, PENDING)


# ---------------------------------------------------------------- tables
def tex_table(path: Path, caption: str, label: str, header: list[str], rows: list[list[str]], colspec: str, note: str = "", wide: bool = False) -> None:
    env, width = ("table*", "\\textwidth") if wide else ("table", "\\columnwidth")
    L = ["% GENERATED by make_paper_results.py", "\\begin{" + env + "}[t]", "\\centering", "\\caption{" + caption + "}", "\\label{" + label + "}", "\\footnotesize",
         "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{" + width + "}{!}{%", "\\begin{tabular}{" + colspec + "}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    L += [" & ".join(r) + " \\\\" for r in rows]
    L += ["\\bottomrule", "\\end{tabular}}"]
    if note:
        L.append("\\\\[2pt]{\\scriptsize " + note + "}")
    L.append("\\end{" + env + "}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def pending_table(path: Path, caption: str, label: str) -> None:
    path.write_text("% GENERATED placeholder\n\\begin{table}[t]\n\\centering\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\footnotesize " + PENDING + "{} (district dev run not yet available)\n\\end{table}\n",
                    encoding="utf-8")


def main_table(out: Path, view: str, res: dict, systems: list[str], title: str, md_lines: list[str]) -> None:
    rows, mrows = [], []
    for s in systems:
        m = res["systems"].get(s)
        if not m:
            continue
        ci = m.get("balanced_accuracy_ci95")
        rows.append([SYSTEM_LABEL.get(s, s), pct(m["coverage"]), pct(m["accuracy"]), pct(m["balanced_accuracy"]) + (f" ({pct(ci[0])}--{pct(ci[1])})" if ci else ""), num3(m["mcc"]),
                     num3(m["f1_claimant"]) + "/" + num3(m["f1_respondent"]), pct(m["answered_only"]["accuracy"])])
        mrows.append(f"| {SYSTEM_LABEL.get(s, s)} | {md(m['coverage'])} | {md(m['accuracy'])} | {md(m['balanced_accuracy'])} | {md(m['mcc'], 'n')} | {md(m['answered_only']['accuracy'])} |")
    tex_table(out / "tables" / f"{view}_main.tex", f"{title}. Claimant-win base rate {pct(res['base_rate_claimant'])}, $n={intg(res['n_cases'])}$. Accuracy and all metrics are over all cases, an unanswered case counts as wrong; "
              "coverage is the share answered; balanced accuracy with 95\\% bootstrap interval.", f"tab:{view}main",
              ["System", "Cov.", "Acc.", "Bal. acc. (95\\% CI)", "MCC", "F1 C/R", "Acc. answered"], rows, "lrrrrrr", "$^\\dagger$ uses the unvalidated respondent-appearance extractor.")
    md_lines += [f"### {title}", f"Base rate {md(res['base_rate_claimant'])}, n = {res['n_cases']}", "", "| System | Coverage | Accuracy (all, abstain=wrong) | Balanced acc. | MCC | Acc. answered only |", "|---|---|---|---|---|---|"] + mrows + [""]


def paired_table(out: Path, view: str, res: dict, systems: list[str], reference: str) -> None:
    rows = []
    for s in systems:
        r = res["paired_vs_reference"].get(s)
        if r:
            rows.append([SYSTEM_LABEL.get(s, s), f"{r['reference_right_other_wrong']}/{r['reference_wrong_other_right']}", pts(r["accuracy_diff_other_minus_reference"]),
                         f"{pts(r['diff_ci95'][0])}, {pts(r['diff_ci95'][1])}", pval(r["mcnemar_p"]), pval(r["holm_adjusted_p"])])
    tex_table(out / "tables" / f"{view}_paired.tex", f"Paired comparison with the reference ({SYSTEM_LABEL.get(reference, reference)}) over all cases, unanswered counted wrong. Difference = other minus reference, in accuracy points; "
              "exact McNemar; Holm step-down across the family.", f"tab:{view}paired", ["System", "Ref. right/wrong", "Diff.", "95\\% CI", "McNemar $p$", "Holm $p$"], rows, "lrrrrr")


def groups_table(out: Path, view: str, data: dict, res: dict, system: str) -> list[dict]:
    rows = group_rows(data, system)
    n = len(data["cases"])
    body = []
    for r in rows:
        g = r["group"]
        body.append([GROUP_LABEL.get(g, g), intg(r["n"]), pct(r["n"] / n), pct(r["base_rate_claimant"]), pct(r["accuracy"]), pct(r["balanced_accuracy"]), num3(r["mcc"]),
                     "descriptive" if r["descriptive_only"] else ""])
    tex_table(out / "tables" / f"{view}_groups.tex", f"{SYSTEM_LABEL.get(system, system)} by how the case ended (ending tag; tag-based, pending validation). All cases, unanswered counted wrong; groups under 50 cases are descriptive only.",
              f"tab:{view}groups", ["Group", "$n$", "Share", "Base rate", "Acc.", "Bal. acc.", "MCC", ""], body, "lrrrrrrl")
    return rows


def decomp_table(out: Path, view: str, data: dict, systems: list[str], key: str, label: str) -> None:
    rows = []
    for s in systems:
        d = decomposition(data, s, key)
        if d:
            rows.append([SYSTEM_LABEL.get(s, s), pct(d["share_of_cases"]), pct(d["share_of_correct"]), pct(d["accuracy_group"]), pct(d["accuracy_rest"])])
    if rows:
        tex_table(out / "tables" / f"{view}_decomp.tex", f"Where the correct answers come from ({label}). Share of cases, share of all correct answers, and accuracy inside and outside the group.", f"tab:{view}decomp",
                  ["System", "Share of cases", "Share of correct", "Acc. in group", "Acc. outside"], rows, "lrrrr")


# ---------------------------------------------------------------- figures
def fig_placeholder(path: Path, text: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=9)
    ax.set_axis_off()
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_riskcov(path: Path, data: dict, res: dict, systems: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts import paper1_metrics as pm

    y = [c["y"] for c in data["cases"]]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    drawn = False
    for s in systems:
        rows = [(x.get("confidence"), x.get("claimant_prevailed_ai") == t) for x, t in zip(data["predictions"].get(s, []), y) if isinstance(x.get("claimant_prevailed_ai"), bool) and x.get("confidence") is not None]
        if len(rows) < 20:
            continue
        rc = pm.risk_coverage([r[0] for r in rows], [r[1] for r in rows], points=20)
        ax.plot([r["coverage"] for r in rc], [r["risk"] for r in rc], marker="o", ms=2.5, lw=1, label=SYSTEM_LABEL.get(s, s).replace("$^\\dagger$", ""))
        drawn = True
    base = 1 - res["base_rate_claimant"]
    ax.axhline(min(base, 1 - base), color="grey", lw=0.7, ls=":", label="always-majority error")
    ax.set_xlabel("coverage (most confident first)")
    ax.set_ylabel("error rate among answered")
    ax.set_ylim(0, 0.7)
    if drawn:
        ax.legend(fontsize=5.5, frameon=False)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_balacc(path: Path, res: dict, systems: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names, vals, lo, hi = [], [], [], []
    for s in systems:
        m = res["systems"].get(s)
        if m and m["balanced_accuracy"] is not None and m.get("balanced_accuracy_ci95"):
            names.append(SYSTEM_LABEL.get(s, s).replace("$^\\dagger$", ""))
            vals.append(100 * m["balanced_accuracy"])
            lo.append(100 * (m["balanced_accuracy"] - m["balanced_accuracy_ci95"][0]))
            hi.append(100 * (m["balanced_accuracy_ci95"][1] - m["balanced_accuracy"]))
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ypos = list(range(len(names)))
    ax.errorbar(vals, ypos, xerr=[lo, hi], fmt="o", ms=3, lw=1, capsize=2)
    ax.axvline(50, color="grey", lw=0.7, ls=":")
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("balanced accuracy, % (all cases, abstain = wrong)", fontsize=7)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_groups(path: Path, rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in rows if r["accuracy"] is not None and r["base_rate_claimant"] is not None]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = list(range(len(rows)))
    ax.bar([i - 0.2 for i in x], [100 * r["base_rate_claimant"] for r in rows], width=0.4, label="claimant base rate")
    ax.bar([i + 0.2 for i in x], [100 * r["accuracy"] for r in rows], width=0.4, label="accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABEL.get(r["group"], r["group"]).split(" (")[0].replace("Ended without a merits decision", "No merits dec.") for r in rows], fontsize=6, rotation=20, ha="right")
    ax.set_ylabel("%")
    ax.legend(fontsize=6, frameon=False)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- flip and leakage
def flip_macros(M: Macros, out: Path, flip: dict | None) -> None:
    fields = [("claimant_prevailed_ai", "AiWinner", "AI winner field"), ("claimant_prevailed_real", "RealWinner", "real winner field"), ("relief_similarity", "ReliefSim", "relief similarity flag"),
              ("verdict", "Verdict", "computed verdict")]
    rows = []
    for k, nm, lab in fields:
        x = flip["v1_judge"]["fields"][k] if flip else None
        M.add("FlipLegacy" + nm, pct(x["rate"]) if x else PENDING, x["rate"] if x else None)
        M.add("FlipLegacy" + nm + "Lo", pct(x["ci95"][0]) if x else PENDING)
        M.add("FlipLegacy" + nm + "Hi", pct(x["ci95"][1]) if x else PENDING)
        M.add("FlipLegacy" + nm + "K", intg(x["flipped_cases"]) if x else PENDING)
        if x:
            rows.append(["Legacy judge", lab, intg(flip["v1_judge"]["n"]), intg(x["flipped_cases"]), f"{pct(x['rate'])} ({pct(x['ci95'][0])}--{pct(x['ci95'][1])})"])
    n = flip["v1_judge"]["n"] if flip else None
    M.add("FlipLegacyN", intg(n) if n else PENDING)
    x2 = flip["v2_real_winner_question"]["fields"]["claimant_prevailed_real"] if flip else None
    M.add("FlipTwoReal", pct(x2["rate"]) if x2 else PENDING)
    M.add("FlipTwoRealLo", pct(x2["ci95"][0]) if x2 else PENDING)
    M.add("FlipTwoRealHi", pct(x2["ci95"][1]) if x2 else PENDING)
    M.add("FlipTwoRealK", intg(x2["flipped_cases"]) if x2 else PENDING)
    M.add("FlipTwoRealN", intg(flip["v2_real_winner_question"]["n"]) if flip else PENDING)
    if x2:
        rows.append(["v2 question", "real winner (cache bypassed)", intg(flip["v2_real_winner_question"]["n"]), intg(x2["flipped_cases"]), f"{pct(x2['rate'])} ({pct(x2['ci95'][0])}--{pct(x2['ci95'][1])})"])
    if rows:
        tex_table(out / "tables" / "flip.tex", "Judge repeatability on Madras High Court dev cases: three identical runs of the same call; a flip is any disagreement among the three. Wilson 95\\% intervals. "
                  "In scoring v2 the AI winner and the relief are computed in code (zero flips by construction).", "tab:flip", ["Judge", "Field", "Cases", "Flipped", "Rate (95\\% CI)"], rows, "llrrr")
    else:
        pending_table(out / "tables" / "flip.tex", "Judge repeatability.", "tab:flip")


def leak_macros(M: Macros, out: Path, leak: dict[str, dict | None]) -> None:
    names = {"role": "Role", "pre": "Pre", "gen": "Gen"}
    rows = []
    for key, nm in names.items():
        a = leak.get(key)
        x = a["conditions"]["rebuilt_vs_original"] if a else None
        for k, f, v in (("Orig", pct, x and x["accuracy_original"]), ("Rebuilt", pct, x and x["accuracy_rebuilt"]), ("Diff", pts, x and x["diff_points"] / 100), ("DiffLo", pts, x and x["diff_ci95_points"][0] / 100),
                        ("DiffHi", pts, x and x["diff_ci95_points"][1] / 100), ("TostLo", pts, x and x["tost_90pct_ci_points"][0] / 100), ("TostHi", pts, x and x["tost_90pct_ci_points"][1] / 100),
                        ("P", pval, x and x["mcnemar_p"])):
            M.add("Leak" + nm + k, f(v) if x else PENDING, v if x else None)
        M.add("Leak" + nm + "N", intg(x["n_paired"]) if x else PENDING)
        M.add("Leak" + nm + "Equiv", ("yes" if x["equivalent_within_margin"] else "no") if x else PENDING)
        if x:
            lab = {"role": "Role cut (primary)", "pre": "Pre-decision rebuild", "gen": "Second generator$^\\ddagger$"}[key]
            rows.append([lab, intg(x["n_paired"]), pct(x["accuracy_original"]), pct(x["accuracy_rebuilt"]), f"{pts(x['diff_points'] / 100)} ({pts(x['diff_ci95_points'][0] / 100)}, {pts(x['diff_ci95_points'][1] / 100)})",
                         f"{pts(x['tost_90pct_ci_points'][0] / 100)}, {pts(x['tost_90pct_ci_points'][1] / 100)}", "yes" if x["equivalent_within_margin"] else "no"])
    drops = {k: -a["conditions"]["rebuilt_vs_original"]["diff_points"] for k, a in leak.items() if a}
    for key, nm in names.items():
        M.add("Leak" + nm + "DropAbs", f"{drops[key]:.1f}" if key in drops else PENDING, drops.get(key))
    M.add("LeakDropMin", f"{min(drops.values()):.1f}" if drops else PENDING, min(drops.values()) if drops else None)
    M.add("LeakDropMax", f"{max(drops.values()):.1f}" if drops else PENDING, max(drops.values()) if drops else None)
    base = leak.get("pre")
    pc = base["conditions"]["positive_control"] if base else None
    M.add("LeakPositiveControl", pct(pc["accuracy"]) if pc else PENDING, pc and pc["accuracy"])
    am = base["conditions"]["amount_mask_vs_original"] if base else None
    for k, f, v in (("Orig", pct, am and am["accuracy_original"]), ("Masked", pct, am and am["accuracy_amount_mask"]), ("Diff", pts, am and am["diff_points"] / 100),
                    ("DiffLo", pts, am and am["diff_ci95_points"][0] / 100), ("DiffHi", pts, am and am["diff_ci95_points"][1] / 100)):
        M.add("LeakAmount" + k, f(v) if am else PENDING, v if am else None)
    rl = base["conditions"].get("relief_amount_within_20pct") if base else None
    for k, v in (("Orig", rl and rl["original"]), ("Masked", rl and rl["amount_masked"]), ("N", rl and rl["n_paired"])):
        M.add("LeakRelief" + k, (intg(v) if k == "N" else pct(v)) if rl else PENDING, v if rl else None)
    if rows:
        tex_table(out / "tables" / "leakage.tex", "Leakage controls on Madras High Court dev cases (zero-shot LLM decider; disposal-field label). Paired winner accuracy on original versus rebuilt inputs, the paired difference in points "
                  "(95\\% CI), the 90\\% interval used for the equivalence test, and whether equivalence within $\\pm5$ points (margin fixed in advance) holds.", "tab:leakage",
                  ["Variant", "$n$", "Original", "Rebuilt", "Diff. (95\\% CI)", "90\\% CI", "Equiv.?"], rows, "lrrrrrr", "$^\\ddagger$ same vendor family as the decider: not an independent check.")
    else:
        pending_table(out / "tables" / "leakage.tex", "Leakage controls.", "tab:leakage")


# ---------------------------------------------------------------- frozen split (docs/paper/district_split_freeze.json, written by scripts.freeze_district_all)
FREEZE = ROOT.parent / "docs" / "paper" / "district_split_freeze.json"
END_LABEL = {"ex_parte_decreed": "Ex parte decree", "decreed": "Decreed (contested or unclear)", "dismissed": "Dismissed", "compromise": "Compromise", "withdrawn": "Withdrawn",
             "dismissed_default": "Dismissed for default", "unknown": "Unknown", "untagged": "No cached text (untagged)"}


def freeze_macros(M: Macros, out: Path, fz: dict | None) -> None:
    keys = ["ex_parte_decreed", "decreed", "dismissed", "compromise", "withdrawn", "dismissed_default", "unknown", "untagged"]
    if not fz:
        for k in ("Dev", "Test", "Total", "TaggedTotal"):
            M.add("DistFreeze" + k, PENDING)
        M.add("DistFreezeDigest", PENDING)
        for e in keys:
            for k in ("Dev", "Test", "Share"):
                M.add("DistEnd" + camel(e) + k, PENDING)
        for st in ("AndhraPradesh", "Telangana", "Bihar"):
            M.add("DistState" + st + "Share", PENDING)
        pending_table(out / "tables" / "dist_endings.tex", "How the district cases ended (ending tag; tag-based, pending validation).", "tab:distendings")
        return
    dev, test = fz["dev_n"], fz["test_n"]
    tot = dev + test
    tagged = tot - fz["counts"]["ending"].get("untagged", {"dev": 0, "test": 0}).get("dev", 0) - fz["counts"]["ending"].get("untagged", {"dev": 0, "test": 0}).get("test", 0)
    M.add("DistFreezeDev", intg(dev), dev)
    M.add("DistFreezeTest", intg(test), test)
    M.add("DistFreezeTotal", intg(tot), tot)
    M.add("DistFreezeTaggedTotal", intg(tagged), tagged)
    M.add("DistFreezeDigest", fz["test_digest"][:16], fz["test_digest"][:16])
    rows = []
    for e in keys:
        c = fz["counts"]["ending"].get(e, {"dev": 0, "test": 0})
        n = c["dev"] + c["test"]
        M.add("DistEnd" + camel(e) + "Dev", intg(c["dev"]), c["dev"])
        M.add("DistEnd" + camel(e) + "Test", intg(c["test"]), c["test"])
        M.add("DistEnd" + camel(e) + "Share", pct(n / tot), n / tot)
        rows.append([END_LABEL[e], intg(c["dev"]), intg(c["test"]), intg(n), pct(n / tot)])
    contested_dev = sum(fz["counts"]["ending"].get(e, {"dev": 0})["dev"] for e in ("decreed", "dismissed"))
    contested_test = sum(fz["counts"]["ending"].get(e, {"test": 0})["test"] for e in ("decreed", "dismissed"))
    M.add("DistFreezeContestedDev", intg(contested_dev), contested_dev)
    M.add("DistFreezeContestedTest", intg(contested_test), contested_test)
    tex_table(out / "tables" / "dist_endings.tex", f"How the {intg(tot)} district cases ended (ending tag; \\tagbased{{}}) and the frozen split: development and test counts per ending, stratified by ending, state and category. "
              "Contested = decreed or dismissed.", "tab:distendings", ["Ending", "Dev", "Test", "All", "Share"], rows, "lrrrr")
    for st in ("Andhra Pradesh", "Telangana", "Bihar"):
        c = fz["counts"]["state"].get(st, {"dev": 0, "test": 0})
        M.add("DistState" + st.replace(" ", "") + "Share", pct((c["dev"] + c["test"]) / tot), (c["dev"] + c["test"]) / tot)


# ---------------------------------------------------------------- name-removal recall
def name_recall(path: Path, pilot_dir: Path, limit: int = 150) -> dict | None:
    """Recall of person-name removal on High Court headers: read from the cached JSON, else computed once (needs spaCy en_core_web_lg and the pilot texts; no model API)."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if not (pilot_dir / "pilot.json").exists():
        return None
    try:
        from scripts.extract_high_court_pilot import clean_text, party_names
        from scripts.redact_names import evaluate_recall

        meta = json.loads((pilot_dir / "pilot.json").read_text(encoding="utf-8"))["cases"]
        items = []
        for c in meta:
            f = pilot_dir / "texts" / f"{c['cnr']}.txt"
            if f.exists():
                items.append({"text": clean_text(f.read_text(encoding="utf-8")), "names": party_names(c["title"])})
            if len(items) >= limit:
                break
        res = evaluate_recall(items)
    except Exception:
        return None
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def recall_macros(M: Macros, r: dict | None) -> None:
    M.add("NameRecallNer", pct(r["recall_ner_alone"]) if r else PENDING, r and r["recall_ner_alone"])
    M.add("NameRecallRules", pct(r["recall_ner_plus_rules"]) if r else PENDING, r and r["recall_ner_plus_rules"])
    M.add("NameRecallNames", intg(r["names_present_in_headers"]) if r else PENDING, r and r["names_present_in_headers"])


# ---------------------------------------------------------------- main
def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None



def appendix_table(out: Path, view: str, res: dict, systems: list[str], title: str) -> None:
    rows = []
    for s in systems:
        m = res["systems"].get(s)
        if m:
            rows.append([SYSTEM_LABEL.get(s, s), pct(m["coverage"]), pct(m["accuracy"]), pct(m["balanced_accuracy"]), num3(m["mcc"])])
    if rows:
        tex_table(out / "tables" / f"{view}_appendix.tex", f"{title}: scripted rule engine (appendix). Accuracy over all cases, an unanswered case counts as wrong.", f"tab:{view}appendix",
                  ["System", "Cov.", "Acc.", "Bal. acc.", "MCC"], rows, "lrrrr", "$^\\dagger$ uses the unvalidated respondent-appearance extractor.")
    else:
        pending_table(out / "tables" / f"{view}_appendix.tex", title + " (appendix: scripted rule engine)", f"tab:{view}appendix")


def merge_gate_off(dist: dict, gate: dict) -> dict:
    """System llm_pipeline_gate_off = the main pipeline answer where it answered, the gate-off re-run answer where the gate escalated. Only added when EVERY escalated case has a gate-off answer;
    otherwise the system is left out (a partly filled system would be compared on a different set)."""
    from scripts.paper1_gate_off import SYSTEM as GS
    gid = {c["case_id"]: p for c, p in zip(gate.get("cases", []), (gate.get("predictions") or {}).get(GS, []))}
    main = dist["predictions"].get("llm_pipeline")
    if main is None:
        return dist
    merged, missing = [], 0
    for c, p in zip(dist["cases"], main):
        if isinstance(p, dict) and p.get("escalated"):
            g = gid.get(c["case_id"])
            if not (isinstance(g, dict) and isinstance(g.get("claimant_prevailed_ai"), bool)):
                missing += 1
            merged.append(g if isinstance(g, dict) else p)
        else:
            merged.append(p)
    if missing:
        return dist
    return {**dist, "predictions": {**dist["predictions"], "llm_pipeline_gate_off": merged}}


def winner_task_macros(M: Macros, out: Path, dist: dict | None) -> None:
    from scripts import winner_task as wt

    keys = [("Compromise", "compromise"), ("Withdrawn", "withdrawn"), ("DismissedDefault", "dismissed_default"), ("Unknown", "unknown"), ("ExParte", "ex_parte_decreed"), ("Decreed", "decreed"), ("Dismissed", "dismissed")]
    if dist is None:
        for k, _ in keys:
            M.add("WtCount" + k, PENDING)
        M.add("WtExcluded", PENDING)
        M.add("WtExcludedLlm", PENDING)
        M.add("WtHeldDismissedDefault", PENDING)
        M.add("WtIncluded", PENDING)
        pending_table(out / "tables" / "winner_task_counts.tex", "Winner task: cases by ending tag and treatment", "tab:wtcounts")
        return
    c = wt.counts(dist["cases"])
    for k, e in keys:
        M.add("WtCount" + k, intg(c["by_ending"].get(e, 0)), c["by_ending"].get(e, 0))
    exc = c["excluded"]
    M.add("WtHeldDismissedDefault", intg(c["held_dismissed_default"]), c["held_dismissed_default"])
    M.add("WtExcludedLlm", intg(c["excluded_llm_label"]), c["excluded_llm_label"])
    M.add("WtExcluded", intg(exc), exc)
    M.add("WtIncluded", intg(c["n"] - exc), c["n"] - exc)
    treat = {"decreed": "contested (primary); winner: claimant", "dismissed": "contested (primary); winner: respondent", "ex_parte_decreed": "default stratum, reported separately; winner: claimant",
             "dismissed_default": "on hold pending a hand check; scoring unchanged; held out of the winner task for now", "compromise": "excluded: no winner", "withdrawn": "excluded: no winner", "unknown": "excluded: ending not determinable"}
    tex_table(out / "tables" / "winner_task_counts.tex", "Winner task: district dev cases by ending tag and how each is treated. No winner label comes from an LLM reading (cases whose label did) are excluded unless the tag fixes the winner.", "tab:wtcounts", ["Ending tag", "Cases", "Treatment"],
              [[e.replace("_", "\\_"), intg(c["by_ending"].get(e, 0)), treat[e]] for e in treat], "lrl")


def primary_macros(M: Macros, out: Path, dist_wt: dict | None, best_llm: str | None) -> None:
    from scripts import paper1_stats as st

    names = ["Best", "Comparator", "Diff", "Lo", "Hi", "P", "Clusters", "ClusterLevel", "N", "MccBest", "MccComp"]
    holm_names = [f"H{camel(str(i))}" for i in range(1, 7)]
    pend = lambda: [M.add("Primary" + n, PENDING) for n in names] + [M.add("Holm" + h + k, PENDING) for h in holm_names for k in ("Pair", "AccA", "AccB", "P", "HolmP", "Reject")]  # noqa: E731
    if dist_wt is None:
        pend()
        pending_table(out / "tables" / "primary_holm.tex", "Primary endpoint and Holm family", "tab:primaryholm")
        return
    best = best_llm or st.select_best_llm(dist_wt)["best"]
    r = st.primary_endpoint(dist_wt, best) if best else {"available": False}
    if not r.get("available"):
        pend()
        pending_table(out / "tables" / "primary_holm.tex", "Primary endpoint and Holm family", "tab:primaryholm")
        return
    sl = lambda x: SYSTEM_LABEL.get(x, x).replace("$^\\dagger$", "")  # noqa: E731
    for n, v, t in (("Best", sl(best), None), ("Comparator", sl(r["comparator"]), None), ("Diff", r["diff"], num3), ("Lo", r["ci95"][0], num3), ("Hi", r["ci95"][1], num3), ("P", r["p_two_sided"], pval),
                    ("Clusters", r["clusters"], intg), ("ClusterLevel", r["cluster_level"].replace("_", "\\_"), None), ("N", r["n_contested"], intg), ("MccBest", r["mcc_a"], num3), ("MccComp", r["mcc_b"], num3)):
        M.add("Primary" + n, t(v) if t else str(v), v)
    fam = st.holm_family(dist_wt, best)
    rows = []
    for i, (key, row) in enumerate(fam["rows"].items(), start=1):
        P = f"HolmH{camel(str(i))}"
        M.add(P + "Pair", key.replace("_", "\\_"))
        if row.get("available"):
            for k, v, f in (("AccA", row["acc_a"], pct), ("AccB", row["acc_b"], pct), ("P", row["p"], pval), ("HolmP", row["holm_p"], pval)):
                M.add(P + k, f(v), v)
            M.add(P + "Reject", "yes" if row["reject"] else "no", row["reject"])
            rows.append([f"H{i}", key.replace("_", "\\_"), pct(row["acc_a"]), pct(row["acc_b"]), pval(row["p"]), pval(row["holm_p"]), "yes" if row["reject"] else "no"])
        else:
            for k in ("AccA", "AccB", "P", "HolmP", "Reject"):
                M.add(P + k, PENDING)
            rows.append([f"H{i}", key.replace("_", "\\_"), "n/a", "n/a", "n/a", "n/a", "not run"])
    for j in range(len(fam["rows"]) + 1, 7):
        for k in ("Pair", "AccA", "AccB", "P", "HolmP", "Reject"):
            M.add(f"HolmH{camel(str(j))}" + k, PENDING)
    tex_table(out / "tables" / "primary_holm.tex", f"Primary endpoint (contested-case MCC, {sl(best)} minus the ending-aware rule, paired, bootstrap clustered by {r['cluster_level'].replace('_', ' ')}): "
              f"{num3(r['diff'])} (95\\% CI {num3(r['ci95'][0])} to {num3(r['ci95'][1])}, $p$ {pval(r['p_two_sided'])}, {r['clusters']} clusters). Holm family, exact McNemar on contested cases.",
              "tab:primaryholm", ["", "Comparison", "Acc. A", "Acc. B", "$p$", "Holm $p$", "Reject"], rows, "llrrrrl")


def fig_rank_reversal(path: Path, res_all: dict | None, res_con: dict | None, systems: list[str]) -> None:
    """Rank of each system by the headline metric (pooled accuracy, all winner-task cases) against its rank by the registered primary metric (contested MCC). Crossing lines = the ranking reverses."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not res_all or not res_con:
        fig_placeholder(path, "pending:\nranking reversal\n(district run)")
        return
    rows = [(s, res_all["systems"][s]["accuracy"], res_con["systems"][s]["mcc"]) for s in systems if s in res_all["systems"] and s in res_con["systems"] and res_all["systems"][s]["accuracy"] is not None and res_con["systems"][s]["mcc"] is not None]
    if len(rows) < 2:
        fig_placeholder(path, "pending:\nranking reversal")
        return
    ra = {s: i + 1 for i, (s, _, _) in enumerate(sorted(rows, key=lambda r: -r[1]))}
    rc = {s: i + 1 for i, (s, _, _) in enumerate(sorted(rows, key=lambda r: -r[2]))}
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    for s, _, _ in rows:
        moved = ra[s] != rc[s]
        ax.plot([0, 1], [ra[s], rc[s]], marker="o", ms=3, lw=1.2 if moved else 0.7, color="#c0392b" if rc[s] > ra[s] else ("#1f4e79" if moved else "grey"))
        ax.text(-0.04, ra[s], SYSTEM_LABEL.get(s, s).replace("$^\\dagger$", ""), ha="right", va="center", fontsize=5.5)
        ax.text(1.04, rc[s], str(rc[s]), ha="left", va="center", fontsize=5.5)
    ax.set_xlim(-1.2, 1.2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["pooled accuracy\n(all cases)", "contested MCC\n(registered primary)"], fontsize=6)
    ax.invert_yaxis()
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_stratum_gain(path: Path, data: dict | None, systems: list[str]) -> None:
    """Per ending stratum: each system's accuracy minus always-claimant's accuracy on the same cases (points). Positive = adds something beyond 'the claimant wins'."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts import winner_task as wt

    if not data or "always_claimant" not in data["predictions"]:
        fig_placeholder(path, "pending:\nper-stratum gain\n(district run)")
        return
    strata = [("default", "Ex parte (default)"), ("contested", "Contested")]
    names = [s for s in systems if s in data["predictions"]]
    ok = {s: [isinstance(p.get("claimant_prevailed_ai"), bool) and p["claimant_prevailed_ai"] == c["y"] for c, p in zip(data["cases"], data["predictions"][s])] for s in names + ["always_claimant"]}
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    w = 0.8 / max(1, len(names))
    shown = 0
    for k, (key, label) in enumerate(strata):
        idx = [i for i, c in enumerate(data["cases"]) if wt.stratum(c.get("ending")) == key]
        if len(idx) < 10:
            continue
        shown += 1
        base = sum(ok["always_claimant"][i] for i in idx) / len(idx)
        for j, s in enumerate(names):
            ax.bar(k + (j - (len(names) - 1) / 2) * w, 100 * (sum(ok[s][i] for i in idx) / len(idx) - base), w * 0.9, color=plt.cm.tab20(j % 20), label=SYSTEM_LABEL.get(s, s).replace("$^\\dagger$", "") if k == 0 else None)
    if not shown:
        plt.close(fig)
        fig_placeholder(path, "pending:\nper-stratum gain")
        return
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(len(strata)))
    ax.set_xticklabels([lb for _, lb in strata], fontsize=6)
    ax.set_ylabel("accuracy minus always-claimant (points)", fontsize=6.5)
    ax.tick_params(axis="y", labelsize=6)
    ax.legend(fontsize=4.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


RELIEF_SYSTEMS = ["llm_zero_shot", "llm_zero_shot_retrieval", "llm_pipeline_gate_off", "llm_pipeline", "claimed_amount"]


def relief_macros(M: Macros, out: Path, rel: dict | None) -> None:
    if rel is None:
        M.add("ReliefEligible", PENDING)
        for s in RELIEF_SYSTEMS:
            for k in ("Strict", "StrictLo", "StrictHi", "Lenient"):
                M.add("Relief" + camel(s) + k, PENDING)
        pending_table(out / "tables" / "relief_strict.tex", "Strict main-amount relief accuracy, contested cases", "tab:reliefstrict")
        return
    M.add("ReliefEligible", intg(rel["n_eligible"]), rel["n_eligible"])
    rows = []
    for s in RELIEF_SYSTEMS:
        v = rel["systems"].get(s)
        for k, f in (("Strict", "strict"), ("StrictLo", None), ("StrictHi", None), ("Lenient", "lenient")):
            if v is None or v["strict"] is None:
                M.add("Relief" + camel(s) + k, PENDING)
            else:
                val = {"Strict": v["strict"], "StrictLo": v["strict_ci95"][0], "StrictHi": v["strict_ci95"][1], "Lenient": v["lenient"]}[k]
                M.add("Relief" + camel(s) + k, pct(val), val)
        if v and v["strict"] is not None:
            rows.append([SYSTEM_LABEL.get(s, "Claimed amount (baseline)" if s == "claimed_amount" else s), pct(v["strict"]) + f" ({pct(v['strict_ci95'][0])}--{pct(v['strict_ci95'][1])})", pct(v["lenient"])])
    tex_table(out / "tables" / "relief_strict.tex", f"Relief amount, contested cases decreed for the claimant with a stated amount ($n={rel['n_eligible']}$). Strict (primary): within 10\\% of the leading rupee figure; "
              "missing, zero or respondent-win answers are wrong. Lenient (secondary): within 20\\% of any of the three leading figures.", "tab:reliefstrict", ["System", "Strict (95\\% CI)", "Lenient"], rows, "lrr")


def partial_macros(M: Macros, part: dict | None) -> None:
    keys = ("Count", "Share")
    if part is None or part.get("decreed_with_text") in (None, 0):
        for k in keys:
            M.add("PartialDecree" + k, PENDING)
        M.add("PartialDecreeOf", PENDING)
        return
    M.add("PartialDecreeCount", intg(part["decreed_partial"]), part["decreed_partial"])
    M.add("PartialDecreeOf", intg(part["decreed_with_text"]), part["decreed_with_text"])
    M.add("PartialDecreeShare", pct(part["share_of_decreed_partial"]), part["share_of_decreed_partial"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--district-run", default=str(DATA / "district_dev"))
    ap.add_argument("--hc-run", default=str(DATA / "hc_dev_pilot"))
    ap.add_argument("--flip", default=str(DATA / "flip_rate.json"))
    ap.add_argument("--leak-pre", default=str(DATA / "hc_dev_leakage"))
    ap.add_argument("--leak-role", default=str(DATA / "hc_dev_leakage_role"))
    ap.add_argument("--leak-gen", default=str(DATA / "hc_dev_leakage_gen2"))
    ap.add_argument("--gate-off-run", default=str(DATA / "district_dev_gate_off"))
    ap.add_argument("--relief", default=str(DATA / "relief_strict.json"))
    ap.add_argument("--partial", default=str(DATA / "partial_decrees.json"))
    ap.add_argument("--published", default=str(ROOT.parent / "docs" / "paper" / "published_benchmarks.json"))
    ap.add_argument("--best-llm", default=None, help="the registered best LLM system (fixed from dev before the test run); default: chosen on the data given (dev reading only)")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--use-first-district-run", action="store_true",
                    help="read data_cache/paper1/district_dev (the FIRST, unfiltered district run). Off by default: the paper's district numbers come from the registered dev table "
                         "(DEV_RESULTS_TABLE_REVIEW.json) through scripts/paper1_review_macros.py")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    # Raw outputs that exist only on a machine we no longer have (High Court pilot predictions, flip-rate and leakage runs, name-recall run): when they are absent, KEEP the
    # aggregates already generated and committed (numbers.json, tables, figures) instead of overwriting them with placeholders. Stated in the paper.
    prev = load(out / "numbers.json") or {"macros": {}, "values": {}}
    kept_prefixes = []
    if not (Path(a.hc_run) / "predictions.json").exists():
        kept_prefixes.append("HcAll")
    if not Path(a.flip).exists():
        kept_prefixes.append("Flip")
    if not all((Path(p_) / "analysis.json").exists() for p_ in (a.leak_pre, a.leak_role, a.leak_gen)):
        kept_prefixes.append("Leak")
    if not (DATA / "name_recall.json").exists():
        kept_prefixes.append("NameRecall")
    snap = {}
    for f in list((out / "tables").glob("*.tex")) + list((out / "figures").glob("*")):
        if f.name.startswith(("HcAll_", "flip", "leakage")):
            snap[f] = f.read_bytes()
    M, md_lines, inputs = Macros(), ["# Generated results", f"Generated {datetime.now(timezone.utc):%Y-%m-%d} at commit {commit()} by scripts/make_paper_results.py. Do not edit.", ""], {}

    def run_view(view: str, data: dict | None, systems: list[str], reference: str, title: str, decomp_key: str | None, group_system: str | None) -> None:
        if data is None:
            placeholder_macros(M, view, systems)
            pending_table(out / "tables" / f"{view}_main.tex", title, f"tab:{view}main")
            pending_table(out / "tables" / f"{view}_paired.tex", title + " (paired)", f"tab:{view}paired")
            pending_table(out / "tables" / f"{view}_groups.tex", title + " (by ending)", f"tab:{view}groups")
            pending_table(out / "tables" / f"{view}_decomp.tex", title + " (decomposition)", f"tab:{view}decomp")
            pending_table(out / "tables" / f"{view}_appendix.tex", title + " (appendix: scripted rule engine)", f"tab:{view}appendix")
            for f in ("riskcov", "balacc", "groups"):
                fig_placeholder(out / "figures" / f"{view}_{f}", "pending:\ndistrict dev run")
            md_lines.extend([f"### {title}", "pending: district dev run not available", ""])
            return None
        res = analyse_view(data, reference)
        view_macros(M, view, data, res, systems, reference, decomp_key)
        main_systems = [x for x in systems if x not in APPENDIX_SYSTEMS]
        main_table(out, view, res, main_systems, title, md_lines)
        appendix_table(out, view, res, [x for x in systems if x in APPENDIX_SYSTEMS], title)
        paired_table(out, view, res, main_systems, reference)
        decomp_table(out, view, data, systems, decomp_key or "", "ex parte decrees" if decomp_key == "ending" else "respondent did not appear (extractor unvalidated)")
        if not (out / "tables" / f"{view}_decomp.tex").exists():
            pending_table(out / "tables" / f"{view}_decomp.tex", title + " (decomposition)", f"tab:{view}decomp")
        if group_system and any(c.get("ending") for c in data["cases"]):
            rows = groups_table(out, view, data, res, group_system)
            n = len(data["cases"])
            seen = set()
            for r in rows:
                seen.add(r["group"])
                P = view + GROUP_KEY.get(r["group"], camel(r["group"]))
                for k, v, f in (("N", r["n"], intg), ("Share", r["n"] / n, pct), ("BaseRate", r["base_rate_claimant"], pct), ("Acc", r["accuracy"], pct), ("BalAcc", r["balanced_accuracy"], pct), ("Mcc", r["mcc"], num3)):
                    M.add(P + k, f(v), v)
            for g in GROUPS:
                if g not in seen:
                    for k in ("N", "Share", "BaseRate", "Acc", "BalAcc", "Mcc"):
                        M.add(view + GROUP_KEY[g] + k, PENDING)
            fig_groups(out / "figures" / f"{view}_groups", rows)
        else:
            pending_table(out / "tables" / f"{view}_groups.tex", title + " (by ending: needs the district ending tags)", f"tab:{view}groups")
            for g in GROUPS:
                for k in ("N", "Share", "BaseRate", "Acc", "BalAcc", "Mcc"):
                    M.add(view + GROUP_KEY[g] + k, PENDING)
            fig_placeholder(out / "figures" / f"{view}_groups", "by-ending view:\ndistrict only")
        fig_riskcov(out / "figures" / f"{view}_riskcov", data, res, [s for s in ("llm_pipeline", "llm_pipeline_outcome_first", "rule_engine") if s in systems])
        fig_balacc(out / "figures" / f"{view}_balacc", res, main_systems)
        return res

    # High Court pilot
    hc = load(Path(a.hc_run) / "predictions.json")
    inputs["hc_predictions"] = sha(Path(a.hc_run) / "predictions.json")
    run_view("HcAll", hc, HC_SYSTEMS, "llm_pipeline_outcome_first", "Madras High Court dev pilot", "respondent_appeared", "llm_pipeline_outcome_first" if hc else None)
    # District
    dist = load(Path(a.district_run) / "predictions.json") if a.use_first_district_run else None
    inputs["district_predictions"] = sha(Path(a.district_run) / "predictions.json")
    gate_doc = load(Path(a.gate_off_run) / "predictions.json")
    inputs["gate_off"] = sha(Path(a.gate_off_run) / "predictions.json")
    if dist and gate_doc:
        dist = merge_gate_off(dist, gate_doc)
    # WINNER TASK: compromise, withdrawn and dismissed_default have no adjudicated winner and are excluded from every district view; the counts are reported (scripts/winner_task.py)
    dist_wt = an.subset_data(dist, ["winner_task"]) if dist else None
    winner_task_macros(M, out, dist)
    res_all = run_view("DistAll", dist_wt, DIST_SYSTEMS, "llm_pipeline_gate_off" if dist_wt and "llm_pipeline_gate_off" in dist_wt["predictions"] else "llm_pipeline", "District dev, winner task (all adjudicated cases)", "ending", "llm_pipeline")
    dist_con = an.subset_data(dist_wt, ["contested"]) if dist_wt else None
    res_con = run_view("DistCon", dist_con, DIST_SYSTEMS, "llm_pipeline_gate_off" if dist_con and "llm_pipeline_gate_off" in dist_con["predictions"] else "llm_pipeline", "District dev, contested cases (primary set)", "ending", None)
    judged_ok = bool(dist_wt) and not any(c.get("v1_judged") is None for c in dist_wt["cases"])
    run_view("DistJud", an.subset_data(dist_wt, ["judged"]) if judged_ok else None, DIST_SYSTEMS, "llm_pipeline", "District dev, v1-judged cases (comparison view)", "ending", None)
    primary_macros(M, out, dist_wt, a.best_llm)
    fig_rank_reversal(out / "figures" / "rank_reversal", res_all, res_con, [x for x in DIST_SYSTEMS if x not in APPENDIX_SYSTEMS])
    fig_stratum_gain(out / "figures" / "stratum_gain", dist_wt, [x for x in DIST_SYSTEMS if x not in APPENDIX_SYSTEMS and x != "always_claimant"])
    # decomposition ACROSS DATASETS only (district vs High Court vs published benchmarks), one system
    ds_system = "llm_zero_shot_retrieval"
    datasets = {"Hc": mix_decomp(hc, ds_system, "respondent_appeared") if hc else None, "Dist": mix_decomp(dist_wt, ds_system, "ending") if dist_wt else None}
    for name, v in published_benchmarks(Path(a.published)).items():
        datasets[camel(name)] = v
    dataset_split_macros(M, out, datasets, ds_system)
    relief_macros(M, out, load(Path(a.relief)))
    inputs["relief"] = sha(Path(a.relief))
    partial_macros(M, load(Path(a.partial)))
    inputs["partial"] = sha(Path(a.partial))
    if dist:
        M.add("DistRealWinnerSources", ", ".join(f"{k} {intg(v)}" for k, v in sorted((dist.get("real_winner_sources") or {}).items())).replace("_", "\\_"))
    else:
        M.add("DistRealWinnerSources", PENDING)
    # flip and leakage
    flip = load(Path(a.flip))
    inputs["flip"] = sha(Path(a.flip))
    flip_macros(M, out, flip)
    leak = {"pre": load(Path(a.leak_pre) / "analysis.json"), "role": load(Path(a.leak_role) / "analysis.json"), "gen": load(Path(a.leak_gen) / "analysis.json")}
    for k, p in (("leak_pre", a.leak_pre), ("leak_role", a.leak_role), ("leak_gen", a.leak_gen)):
        inputs[k] = sha(Path(p) / "analysis.json")
    leak_macros(M, out, leak)
    fz = load(FREEZE)
    inputs["freeze"] = sha(FREEZE)
    freeze_macros(M, out, fz)
    rec = name_recall(DATA / "name_recall.json", ROOT / "data_cache" / "hc_pilot")
    inputs["name_recall"] = sha(DATA / "name_recall.json")
    recall_macros(M, rec)
    # review fixes (22 Nov 2026): every number from scripts.paper1_review_fixes / paper1_review_local / nyaya_audit_checks / paper1_contamination_scan, plus tables dev_*.tex
    from scripts import paper1_review_macros as rm
    inputs.update(rm.build(M, out))
    # every macro the paper text uses must exist: an input that is not available yet becomes a VISIBLE [pending] marker, and the list is printed so a typo cannot hide as one
    import re as _re
    used = set()
    for tf in list((out.parent / "sections").glob("*.tex")) + list((out / "tables").glob("*.tex")):
        used |= set(_re.findall(r"\\(Num[A-Za-z]+)", tf.read_text(encoding="utf-8")))
    missing = sorted(u for u in used if u not in M.items)
    for u in missing:
        M.items[u] = PENDING
        M.raw[u] = None
    if missing:
        print(f"{len(missing)} macros used in the paper have no input yet (shown as [pending]): " + ", ".join(missing[:60]) + (" ..." if len(missing) > 60 else ""))
    # keep the committed aggregates for inputs whose raw files are gone (macros, tables and figures)
    for pre in kept_prefixes:
        for k, v in prev["macros"].items():
            if k.startswith("Num" + pre) and not k.startswith("NumLeakLoc"):   # LeakLoc* = the local-model leakage check of the review fixes (regenerated from leakage_local.json, not committed aggregates)
                M.items[k] = v
                M.raw[k] = prev["values"].get(k)
    for f, b in snap.items():
        if any(f.name.startswith(x) for x in ("HcAll_", "flip", "leakage")) and (("HcAll" in kept_prefixes and f.name.startswith("HcAll_")) or ("Flip" in kept_prefixes and f.name.startswith("flip"))
                                                                                  or ("Leak" in kept_prefixes and f.name.startswith("leakage"))):
            f.write_bytes(b)
    if kept_prefixes:
        md_lines += ["", f"Kept from the committed aggregates (raw outputs not on this machine): {', '.join(kept_prefixes)}."]
    # write
    (out / "numbers.tex").write_text(M.tex(), encoding="utf-8")
    (out / "numbers.json").write_text(json.dumps({"macros": M.items, "values": M.raw}, indent=1, default=str), encoding="utf-8")
    (out / "results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"script": "backend/scripts/make_paper_results.py", "commit": commit(), "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                                                   "inputs_sha256_16": inputs, "district_available": dist is not None, "macros": len(M.items)}, indent=1), encoding="utf-8")
    print(f"wrote {len(M.items)} macros, tables, figures -> {out}; district run available: {dist is not None}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
