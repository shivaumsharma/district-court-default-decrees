"""Main figure of the short paper: (a) forest plot of the headline differences (system MCC minus case-type MCC, paired court-cluster 95% interval; the numbers are read from the paper's
own table source so they cannot drift) plus the S1 party-swapped row; (b) pooled accuracy against the default share (from design_2x2.json). CPU only.

  python -X utf8 -m scripts.paper_main_figure     (from backend/)    Output: paper/generated/figures/main_forest_mix.pdf and .png
  python -X utf8 -m scripts.paper_main_figure --springer   Springer variant without the non-debt rows (they are in nondebt_swap.pdf):
                                                           main_forest_mix_springer.pdf and .png
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# Paths are for this public repository: aggregate inputs live in results/json/ and paper/generated/tables/, outputs go to paper/generated/figures/.
RF = ROOT / "results" / "json"
OUT = ROOT / "paper" / "generated" / "figures"
TAB = ROOT / "paper" / "generated" / "tables" / "tab_headline_short.tex"
S1 = ROOT / "results" / "json" / "s1_analysis.json"
plt.rcParams.update({"font.family": "serif", "font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, GREEN, RED = "#0072B2", "#D55E00", "#666666", "#009E73", "#CC0000"

LABEL = {"always_claimant": "Always claimant", "case_type_lr": "Case type (logistic regression)", "tfidf_lr": "TF-IDF, description", "inlegalbert_description": "InLegalBERT, description",
         "inlegalbert_extract": "InLegalBERT, extract", "metadata_length": "Metadata and length", "procedure_only": "Procedure-only", "d_zs": "Zero-shot LLM, description",
         "first_zsr (description)": "Zero-shot LLM + retrieval, description (†)", "d_zsr_at_filing": "Zero-shot LLM + retrieval, procedure-masked (†)", "d_pipeline_gate_off": "Staged pipeline, gate off",
         "retrieval_top1": "Retrieval-only (†)"}
SHOW = list(LABEL)


def num(s: str) -> float:
    s = s.replace("$", "").replace("\\", "").replace("{,}", "").strip()
    return float(s)


def parse_table() -> dict:
    rows = {}
    for ln in TAB.read_text(encoding="utf-8").splitlines():
        if "&" not in ln or "toprule" in ln or "Set and system" in ln:
            continue
        cells = [c.strip().rstrip("\\").strip() for c in ln.split("&")]
        if len(cells) < 6:
            continue
        m = re.match(r"(.+?)\s*\(\s*(.+?)\s+to\s+(.+?)\)\s*$", cells[4])
        if not m:
            continue
        rows[re.sub(r"\$\^\{.*?\}\$", "", cells[0]).strip()] = (num(m.group(1)), num(m.group(2)), num(m.group(3)))
    return rows


def main() -> int:
    import sys
    springer = "--springer" in sys.argv
    t = parse_table()
    s1 = json.loads(S1.read_text(encoding="utf-8"))["pooled"]["swapped_minus_case_type"]
    spec = [("Fully contested, prompt", None, None),
            ("H1 (n 629)", "H1 fully contested, prompt", BLUE), ("H2 (n 1,337)", "H2 fully contested, prompt", BLUE), ("H1+H2 (n 1,966)", "H1+H2 fully contested, prompt", BLUE), ("H1+H2 (n 1,966), no case-type line", "H1+H2 fully contested, prompt without the case-type line", "#7B3294"), ("Dev (n 1,861), clean-category prompt", "Dev fully contested, prompt (clean category)", GREY),
            ("Fully contested, LoRA fine-tuned 1.5B", None, None),
            ("H1 (n 629)", "H1, fine-tuned LLM", ORANGE), ("H2 (n 1,337)", "H2, fine-tuned LLM", ORANGE),
            ("Outside debt recovery, prompt", None, None),
            ("H1 (n 193)", "H1, non-debt categories, prompt", GREEN), ("H2 (n 384)", "H2, non-debt categories, prompt", GREEN), ("H1+H2 (n 577)", "H1+H2, non-debt categories, prompt", GREEN),
            ("H1+H2 (n 577), party words swapped", "SWAP", RED)]
    if springer:
        spec = spec[:spec.index(("Outside debt recovery, prompt", None, None))]
    fig = plt.figure(figsize=(10.5, 4.7 if springer else 5.0))
    a = fig.add_axes([0.255, 0.20, 0.245, 0.69])
    b = fig.add_axes([0.765, 0.58, 0.225, 0.31])
    a.axvspan(-0.05, 0.05, color="0.92", zorder=0)
    a.axvline(0, color="0.2", lw=0.8, zorder=1)
    y = len(spec)
    ticks, labs = [], []
    for lab, key, col in spec:
        y -= 1
        if key is None:
            a.text(-0.395, y - 0.05, lab, ha="left", va="center", fontsize=11, fontweight="bold")
            continue
        d, lo, hi = (s1["diff"], s1["ci95"][0], s1["ci95"][1]) if key == "SWAP" else t[key]
        a.plot([lo, hi], [y, y], color=col, lw=1.8, zorder=3)
        a.plot([d], [y], marker="D" if key == "SWAP" else "o", ms=5, color=col, mfc="white" if key == "SWAP" else col, zorder=4)
        a.text(1.03, y, f"{d:+.3f} ({lo:+.3f}, {hi:+.3f})".replace("-", "−"), ha="left", va="center", fontsize=9.6, transform=a.get_yaxis_transform(), clip_on=False)
        ticks.append(y)
        labs.append(lab)
    a.set_yticks(ticks)
    a.set_yticklabels(labs, fontsize=10.8)
    a.set_xlim(-0.40, 0.45)
    a.set_ylim(-0.7, len(spec) - 0.1)
    a.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
    a.text(1.03, len(spec) - 0.35, "difference (95% interval)", transform=a.get_yaxis_transform(), ha="left", va="center", fontsize=9.6, style="italic")
    a.set_xlabel("system MCC minus case-type MCC (95% interval)", fontsize=10.8)
    a.set_title("(a) MCC minus case-type MCC", fontsize=12.2, pad=8)
    a.tick_params(labelsize=10.5)
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
    # panel (b)
    res = json.loads((RF / "design_2x2.json").read_text(encoding="utf-8"))
    curve = res["default_share_curve"]
    pal = [c for i, c in enumerate(plt.cm.tab10.colors) if i != 3]
    j = 0
    for k in SHOW:
        if k in curve:
            c = curve[k]
            red = k == "always_claimant"
            col = "C3" if red else pal[j % len(pal)]
            j += 0 if red else 1
            b.plot([100 * p["default_share"] for p in c], [100 * p["pooled_accuracy"] for p in c], lw=2.2 if red else 1.3, color=col, label=LABEL[k])
    b.axvline(100 * res["weighted_default_share"], color="0.3", ls=":", lw=0.8)
    b.text(100 * res["weighted_default_share"], 26, " dev mix", fontsize=9.5)
    b.set_xlabel("default (ex parte) share, %", fontsize=10.8)
    b.set_ylabel("pooled accuracy, %", fontsize=10.8)
    b.tick_params(labelsize=10.5)
    b.set_title("(b) Accuracy depends on the mix", fontsize=12.2)
    h, l = b.get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.2, loc="upper left", bbox_to_anchor=(0.685, 0.49), ncol=1, frameon=False, handlelength=1.6, labelspacing=0.3)
    fig.text(0.01, 0.012, "Development row: clean-category rerun of the prompt. † retrieval rows used a precedent pool that was not time-restricted. Panel (a): prompt = frozen sarvam-105b.", fontsize=9.3)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = "main_forest_mix_springer" if springer else "main_forest_mix"
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=170, bbox_inches="tight")
    print("parsed rows:", sorted(t))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
