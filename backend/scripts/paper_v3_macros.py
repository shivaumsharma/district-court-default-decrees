"""Writes the tables of the v3 paper (paper/generated/tables/v3_*.tex) from stored result files. CPU only; no model call.

  python -X utf8 -m scripts.paper_v3_macros      (from backend/)
Sources: review_fixes/paper_v3_analyses.json (R12), fewshot.json (R13), fewshot_h1.json (R14), paper_v3_auroc.json (R15), e3/e3_groq_prefix.json (R10), paper/generated/tables/dev_2x2.tex and r3_definitions.tex (rows filtered, renamed).
Holm rule used in every table: one family per table, the nine models of the main comparison (eight earlier models plus the four-shot prompt); the TF-IDF row that used the outcome-aware LLM category is dropped.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RF = ROOT / "backend" / "data_cache" / "paper1" / "review_fixes"
E3 = ROOT / "backend" / "data_cache" / "paper1" / "e3"
OUT = ROOT / "paper" / "generated" / "tables"  # path in this public repository
FROZEN = "Frozen prompt, sarvam-105b"
DROP = "TF-IDF + case type (LLM category feature)"


def sg(x: float, d: int = 3) -> str:
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.{d}f}"


def rng(c) -> str:
    return f"{sg(c[0])} to {sg(c[1])}"


def pf(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def star(lines) -> str:
    """Full-width table scaled to the text width."""
    s = "\n".join(lines)
    s = s.replace("\\begin{table}[t]", "\\begin{table*}[t]").replace("\\end{table}", "\\end{table*}")
    s = s.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")
    return s + "\n"


def holm(ps: dict) -> dict:
    order = sorted(ps, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def headline_row(label: str, d: dict, mark: str = "") -> str:
    t = d["tost"]
    return (f"{label}{mark} & {d['n']:,} & {sg(d['mcc'])} & {sg(d['case_type_mcc'])} & {sg(d['diff'])} ({rng(d['ci95'])}) & {sg(d['upper_one_sided_95'])} & {pf(t['0.05']['p'])} & {pf(t['0.07']['p'])} \\\\")


def plain(name: str) -> str:
    """Old internal system names to plain words."""
    r = [("Procedure-only LR (supervised; H3)", "Procedure-only LR (supervised, trained on all rows)"), ("Metadata + length LR (supervised; H5)", "Metadata + length LR (supervised)"),
         ("Retrieval-only top-1 (H4)", "Retrieval-only top-1 (not time-restricted)"),
         ("Sarvam zsr procedure-masked (v2 extract; S2)", "Sarvam zero-shot + retrieval, procedure-masked (extract; not time-restricted)"),
         ("Sarvam zsr procedure-masked (description; S2)", "Sarvam zero-shot + retrieval, procedure-masked (description; not time-restricted)"),
         ("Sarvam zero-shot + retrieval (description, first run)", "Sarvam zero-shot + retrieval (description; not time-restricted)"),
         ("Sarvam zero-shot + retrieval (v2 extract)", "Sarvam zero-shot + retrieval (extract; not time-restricted)"),
         ("Llama 3.1 8B zero-shot + retrieval (v2 extract)", "Llama 3.1 8B zero-shot + retrieval (extract; not time-restricted)"),
         ("Qwen2.5 7B zero-shot + retrieval (v2 extract)", "Qwen2.5 7B zero-shot + retrieval (extract; not time-restricted)"),
         ("Pipeline, gate off (description)", "Staged pipeline, gate off (description)"), ("Pipeline, gated (description, first run)", "Staged pipeline, gated (description)"),
         ("v2 extract", "extract")]
    for a, b in r:
        name = name.replace(a, b)
    return name


def main() -> int:
    a = json.loads((RF / "paper_v3_analyses.json").read_text(encoding="utf-8"))
    fs = json.loads((RF / "fewshot.json").read_text(encoding="utf-8"))
    h1f = json.loads((RF / "fewshot_h1.json").read_text(encoding="utf-8"))
    h1f = {**h1f, "n": h1f["rows_answered"]}
    au = json.loads((RF / "paper_v3_auroc.json").read_text(encoding="utf-8"))
    ch = "C+H2, sarvam-105b"

    # ---- headline (MCC)
    h2 = json.loads((RF / "h2_analysis.json").read_text(encoding="utf-8"))
    r17 = json.loads((RF / "r17_analysis.json").read_text(encoding="utf-8"))
    rows = [headline_row("H1 held-out, fully contested", a["h1"]["fully_contested_answered"][ch]), headline_row("H2 held-out, fully contested", h2["H2"]["fully_contested_mcc"]),
            headline_row("H1+H2, fully contested", h2["H1_plus_H2"]["fully_contested_mcc"]), headline_row("Dev, fully contested", a["dev"]["fully_contested"][ch], "$^{\\dagger}$"),
            headline_row("Dev, four-shot prompt", fs["all"], "$^{\\ddagger}$"),
            headline_row("Dev, fine-tuned LLM (LoRA)", r17["llm"]["dev_fully_contested"], "$^{\\S}$"), headline_row("H1, fine-tuned LLM (LoRA)", r17["llm"]["heldout_apts"], "$^{\\S}$"),
            headline_row("H2, fine-tuned LLM (LoRA)", r17["llm"]["heldout_apts2"], "$^{\\S}$"), "\\midrule",
            headline_row("H1, non-debt categories", a["h1"]["fully_contested_answered_non_debt"][ch]), headline_row("H2, non-debt categories", h2["H2"]["non_debt_mcc"]),
            headline_row("H1+H2, non-debt categories", h2["H1_plus_H2"]["non_debt_mcc"]), headline_row("Dev, non-debt categories", a["dev"]["fully_contested_non_debt"][ch], "$^{\\dagger}$"),
            headline_row("Dev, four-shot, non-debt", fs["non_debt"], "$^{\\ddagger}$"), headline_row("H1, four-shot, non-debt", h1f, "$^{\\ddagger}$"), headline_row("H2, four-shot, non-debt", h2["H2"]["non_debt_fourshot_mcc"], "$^{\\ddagger}$")]
    T = ["% GENERATED by paper_v3_macros.py", "\\begin{table*}[t]", "\\centering", "\\small",
         "\\caption{The headline comparison: contested MCC of the frozen prompt (\\texttt{sarvam-105b}) minus the case-type baseline (pre-decision categoriser), paired, court-cluster bootstrap (10{,}000 replicates). The one-sided 95\\% upper limit bounds how far the prompt can exceed case type and needs no margin; the TOST columns give the equivalence $p$ for margins of 0.05 and 0.07 MCC, chosen after the intervals were seen. $^{\\dagger}$ Clean-category rerun of the dev prompt (R18), per-fold thresholds on the training folds' fully contested rows; the first run, with an outcome-aware category line, scored $-$0.033 (Section~\\ref{sec:cleanbaseline}). $^{\\ddagger}$ Registered later (R13, R14), without that line; the four-shot rows on H1 and H2 were run on non-debt rows only. $^{\\S}$ LoRA fine-tuned Qwen2.5-1.5B-Instruct (R17): out-of-fold on dev, one final adapter applied once to H1 and H2, dev-wide threshold.}",
         "\\label{tab:headline}", "\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
         "Set & $n$ & Prompt MCC & Case type MCC & Difference (95\\% CI) & Upper 95\\% & TOST $p$ ($\\pm$0.05) & TOST $p$ ($\\pm$0.07) \\\\", "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (OUT / "v3_headline.tex").write_text(star(T), encoding="utf-8")

    # ---- Holm tables: one family of nine models per table
    def family(src: dict, four: dict, lora: dict) -> dict:
        d = {}
        for k, v in src.items():
            if k == DROP:
                continue
            name = FROZEN if k == ch else k.replace("C+H2", "frozen prompt")
            name = name.replace("Qwen2.5 14B, frozen prompt", "Qwen2.5 14B, frozen prompt$^{\\dagger}$")
            d[name] = dict(v)
        d["Four-shot prompt$^{\\ddagger}$"] = dict(four)
        d["Fine-tuned LLM (LoRA)$^{\\S}$"] = dict(lora)
        hp = holm({k: v["p_two_sided"] for k, v in d.items()})
        for k in d:
            d[k]["p_holm"] = hp[k]
        return d

    def model_rows(d: dict) -> list:
        order = sorted(d, key=lambda k: d[k]["p_two_sided"])
        return [f"{k} & {d[k]['n']:,} & {sg(d[k]['mcc'])} & {sg(d[k]['diff'])} ({rng(d[k]['ci95'])}) & {pf(d[k]['p_two_sided'])} & {pf(d[k]['p_holm'])} \\\\" for k in order]

    dev = family(a["dev"]["fully_contested"], fs["all"], r17["llm"]["dev_fully_contested"])
    H = ["% GENERATED by paper_v3_macros.py", "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
         "\\caption{Dev fully contested rows (1{,}861): each model minus the case-type baseline (case type MCC $+0.293$), with the two-sided court-cluster bootstrap $p$ and the Holm step-down $p$ over these ten models (the same family as Table~\\ref{tab:nondebt}). $^{\\dagger}$ Partly run (814 rows; its own case-type MCC $+0.271$). $^{\\ddagger}$ Registered after the first eight, included in the family. $^{\\S}$ Registered later (R17), included in the family; single seed. The frozen-prompt row is the clean-category rerun (R18), with per-fold thresholds on the training folds' fully contested rows; the Llama and Qwen rows still carry the earlier category line.}",
         "\\label{tab:holm}", "\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule", "Model & $n$ & MCC & minus case type (95\\% CI) & $p$ & Holm $p$ \\\\", "\\midrule"] + model_rows(dev) + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "v3_holm.tex").write_text(star(H), encoding="utf-8")
    nd = family({k.replace("Qwen2.5 14B, C+H2", "Qwen2.5 14B, C+H2"): v for k, v in a["dev"]["fully_contested_non_debt"].items()}, fs["non_debt"], r17["llm"]["dev_non_debt"])
    N = ["% GENERATED by paper_v3_macros.py", "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
         "\\caption{Dev fully contested rows outside the debt-recovery category (" + f"{a['dev']['non_debt_n']}" + " rows, case-type MCC $+0.081$); same ten-model Holm family as Table~\\ref{tab:holm}. $^{\\dagger}$ Partly run (219 rows). $^{\\ddagger}$ Registered later and without the category line; its registered AUROC lead is not confirmed on held-out data (Section~\\ref{sec:rnondebt}). $^{\\S}$ LoRA fine-tuned LLM (R17).}",
         "\\label{tab:nondebt}", "\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule", "Model & $n$ & MCC & minus case type (95\\% CI) & $p$ & Holm $p$ \\\\", "\\midrule"] + model_rows(nd) + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "v3_nondebt.tex").write_text(star(N), encoding="utf-8")

    # ---- threshold-free AUROC table (R15)
    def ar(d, k):
        x = d[k]
        m = x["minus_case_type"]
        return f"{x['auroc']:.3f} ({sg(m['diff'])}; {rng(m['ci95'])})"

    dv, dn, h1 = au["dev"]["fully_contested"], au["dev"]["non_debt"], au["h1"]["non_debt"]
    hz = au["h1"]["non_debt_zero_shot_rows"]
    A = ["% GENERATED by paper_v3_macros.py", "\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
         "\\caption{Threshold-free comparison (R15): AUROC of the prompts' probabilities against the AUROC of the case-type score, with the paired court-cluster difference and its 95\\% interval. Outside debt recovery the case-type score is near chance (three categories).}",
         "\\label{tab:auroc}", "\\begin{tabular}{@{}lrrll@{}}", "\\toprule", "Rows & $n$ & Case type & Frozen prompt (diff.; CI) & Four-shot (diff.; CI) \\\\", "\\midrule",
         f"Dev, fully contested & {dv['n']:,} & {dv['case_type']['auroc']:.3f} & {ar(dv, 'frozen_prompt_zero_shot')} & {ar(dv, 'four_shot')} \\\\",
         f"Dev, non-debt & {dn['n']:,} & {dn['case_type']['auroc']:.3f} & {ar(dn, 'frozen_prompt_zero_shot')} & {ar(dn, 'four_shot')} \\\\",
         f"H1, non-debt & {h1['n']:,} & {h1['case_type']['auroc']:.3f} & {ar(hz, 'zero_shot_frozen_prompt')} & {ar(h1, 'four_shot')} \\\\", "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "v3_auroc.tex").write_text(star(A), encoding="utf-8")

    # ---- AUROC against trained text models (R16): see paper_v3_tables2.py

    # ---- Groq (appendix uses the older table of appendix_h1; kept for completeness)
    g = json.loads((E3 / "e3_groq_prefix.json").read_text(encoding="utf-8"))["common_rows"]
    G = ["% GENERATED by paper_v3_macros.py", "\\begin{table}[t]", "\\centering", "\\small", "\\caption{Prompted free-tier models, 298 common dev rows (R10), contested MCC. Case type: " + f"{sg(g['case_type']['mcc'])} ({rng(g['case_type']['ci95'])})." + " The prompt carried the outcome-aware category line.}",
         "\\label{tab:groqv3}", "\\begin{tabular}{@{}lrl@{}}", "\\toprule", "Model & MCC & minus case type \\\\", "\\midrule"]
    for k in ("gpt-oss-120b", "gpt-oss-20b", "qwen3.8-27b"):
        G.append(f"\\texttt{{{k}}} & {sg(g[k]['mcc'])} & {sg(g[k]['minus_case_type'])} ({rng(g[k]['minus_case_type_ci95'])}) \\\\")
    G += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / "v3_groq.tex").write_text("\n".join(G) + "\n", encoding="utf-8")

    # ---- compact and full 2x2 (renamed, retrieval rows marked)
    src = (OUT / "dev_2x2.tex").read_text(encoding="utf-8").splitlines()
    keep = ["Always claimant", "Case-type-only LR", "TF-IDF + LR, description", "InLegalBERT fine-tuned, description", "InLegalBERT fine-tuned, v2 extract", "Procedure-only LR", "Metadata + length LR", "Sarvam zero-shot (v2 extract)", "Sarvam zsr procedure-masked (v2 extract", "Llama 3.1 8B zero-shot (v2 extract)"]
    body = []
    for ln in src:
        if any(ln.startswith(k) for k in keep):
            c = [x.strip().rstrip("\\").strip() for x in ln.split("&")]
            body.append(f"{plain(c[0])} & {c[1]} & {c[2]} & {c[3]} & {c[5]} & {c[6]} & {c[7]} \\\\")
    C = ["% GENERATED by paper_v3_macros.py", "\\begin{table*}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
         "\\caption{Development split: selected systems on all winner-task cases (pooled, registered weights) and on candidate contested cases. Ranks are among the systems of Appendix~\\ref{app:full2x2} that have the metric (16 by pooled accuracy, 20 by contested MCC). Always-claimant is first on pooled accuracy and has contested MCC 0 by construction. The case-type row uses the earlier LLM category, which differs from the pre-decision baseline by $-0.006$ MCC (Appendix~\\ref{app:h1ct}); the zero-shot rows' prompts carried the same category line. The procedure-only row is trained on all rows; the model trained on contested rows only (Section~\\ref{sec:rshortcut}) scores $+$0.597 on this set. Dev only.}",
         "\\label{tab:dev2x2}", "\\begin{tabular}{@{}lrrrlrr@{}}", "\\toprule", "System & All: acc. & All: MCC & Cand. contested: acc. & Cand. contested: MCC (95\\% CI) & Rank (accuracy) & Rank (MCC) \\\\", "\\midrule"] + body + ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (OUT / "v3_2x2_compact.tex").write_text(star(C), encoding="utf-8")
    full = "\n".join(plain(ln) if ln[:1].isalpha() else ln for ln in src).replace("\\label{tab:dev2x2}", "\\label{tab:dev2x2full}")
    (OUT / "v3_2x2_full.tex").write_text(full + "\n", encoding="utf-8")

    # ---- definitions stress test: scale to the page
    d = (OUT / "r3_definitions.tex").read_text(encoding="utf-8")
    d = d.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")
    d = re.sub(r"\\begin\{table\}\[[a-z]*\]", "\\\\begin{table*}[t]", d).replace("\\end{table}", "\\end{table*}")
    (OUT / "v3_defs.tex").write_text(d.replace("C+H2", "Frozen prompt"), encoding="utf-8")
    for src_, dst_ in (("r3_time", "v3_time"), ("r3_external", "v3_external")):
        (OUT / f"{dst_}.tex").write_text((OUT / f"{src_}.tex").read_text(encoding="utf-8").replace("C+H2", "frozen prompt"), encoding="utf-8")
    print("tables written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
