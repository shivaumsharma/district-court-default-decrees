"""Accuracy reported by Nigam and colleagues, by input (appendix 'Audit of prior Indian benchmarks'). Numbers are copied from the papers' own tables (checked against the PDFs on 30 Nov 2026):
PredEx Table 3 (accuracy column), TathyaNyaya Table 4 (NyayaFacts test data, trained on NyayaFacts single), NyayaRAG Table 3 (accuracy column). Writes paper/generated/figures/g_priorwork_input.{pdf,png}.
Run:  python -X utf8 audits/own/g_priorwork_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "research" / "paper" / "generated" / "figures"
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
# (group, model label, accuracy in %, kind)
POINTS = [
    ("PredEx: case proceedings", "RoBERTa-large", 78.22, "enc"), ("PredEx: case proceedings", "XLNet-large", 77.07, "enc"), ("PredEx: case proceedings", "InLegalBERT", 75.26, "enc"),
    ("PredEx: case proceedings", "Gemini Pro", 58.08, "llm"), ("PredEx: case proceedings", "Llama-2-7B few-shot", 57.26, "llm"), ("PredEx: case proceedings", "Llama-2-7B instruction-tuned", 51.77, "llm"),
    ("NyayaRAG: case text only", "single-label", 62.27, "llm"), ("NyayaRAG: case text only", "multi-label", 53.10, "llm"),
    ("NyayaRAG: case facts only", "single-label", 51.13, "llm"), ("NyayaRAG: case facts only", "multi-label", 53.71, "llm"),
    ("TathyaNyaya: expert-marked facts", "XLNet-large", 60.61, "enc"), ("TathyaNyaya: expert-marked facts", "InLegalBERT", 59.32, "enc"), ("TathyaNyaya: expert-marked facts", "FactLegalLlama", 53.86, "llm"),
]
GROUPS = ["PredEx: case proceedings", "NyayaRAG: case text only", "NyayaRAG: case facts only", "TathyaNyaya: expert-marked facts"]
fig, ax = plt.subplots(figsize=(3.3, 2.4))
for gi, g in enumerate(GROUPS):
    y = len(GROUPS) - 1 - gi
    for _g, lab, acc, kind in [p for p in POINTS if p[0] == g]:
        ax.scatter(acc, y, marker="o" if kind == "enc" else "D", s=22, color="#0072B2" if kind == "enc" else "#D55E00", zorder=3)
ax.axvline(50, color="#888888", lw=0.8, ls="--")
ax.axvline(52.28, color="#888888", lw=0.8, ls=":")
ax.set_yticks(range(len(GROUPS)))
ax.set_yticklabels(list(reversed(GROUPS)), fontsize=6.3)
ax.set_xlim(45, 82)
ax.set_xlabel("Accuracy reported, %")
ax.scatter([], [], marker="o", color="#0072B2", s=22, label="fine-tuned encoder")
ax.scatter([], [], marker="D", color="#D55E00", s=22, label="LLM")
ax.legend(frameon=False, fontsize=6.3, loc="center right", bbox_to_anchor=(1.0, 0.55))
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"g_priorwork_input.{ext}", dpi=200)
print("written")
