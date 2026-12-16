"""Figures for the paper (review items 17 to 19): case flow with default against contested outcomes, and the debt against non-debt comparison.

Reads audits/own/g_selection_tables.json (written by g_selection_tables.py; counts and stored predictions only) and writes paper/generated/figures/g_case_flow.{pdf,png} and g_debt_nondebt.{pdf,png}.
Run:  python -X utf8 audits/own/g_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "research" / "paper" / "generated" / "figures"
D = json.loads((HERE / "g_selection_tables.json").read_text(encoding="utf-8"))
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#555555"


def pct(x):
    return f"{100 * x:.1f}%"


def box(ax, x, y, w, h, text, fc="#F2F2F2", ec="#888888", fs=7):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec=ec, lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.15)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": "#666666", "shrinkA": 0, "shrinkB": 0})


def case_flow():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 3.6), gridspec_kw={"width_ratios": [1.75, 1]})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(a) From archived cases to the scored rows", fontsize=8, loc="left")
    cols = {"H1": 0.26, "H2": 0.76}
    for name, cx in cols.items():
        fl = {r["stage"].strip(): r for r in D["flow"][name]}
        dv = D["default_vs_contested"][name]
        ax.text(cx, 0.955, name, ha="center", fontsize=8, fontweight="bold", color=BLUE if name == "H1" else ORANGE)
        eng = fl["English cases with text"]["n"]
        box(ax, cx, 0.855, 0.46, 0.085, f"English cases with text\n{eng:,}", fs=6.5)
        box(ax, cx, 0.715, 0.46, 0.105, f"Winner-task judgments\n{dv['winner_task']:,}; claimant {pct(dv['always_claimant_accuracy_winner_task'])}", fs=6.5)
        arrow(ax, cx, 0.812, cx, 0.768)
        box(ax, cx - 0.12, 0.53, 0.215, 0.16, f"Ex parte\ndecrees\n{dv['ex_parte']:,} ({pct(dv['ex_parte_share'])})", fc="#FBE3D6", ec=ORANGE, fs=6)
        box(ax, cx + 0.12, 0.53, 0.215, 0.16, f"Decreed or\ndismissed\n{dv['candidate_contested']:,}\nclaimant {pct(dv['always_claimant_accuracy_candidate'])}", fs=6)
        arrow(ax, cx - 0.07, 0.662, cx - 0.12, 0.603)
        arrow(ax, cx + 0.07, 0.662, cx + 0.12, 0.603)
        box(ax, cx + 0.12, 0.335, 0.215, 0.13, f"Fully contested\n{dv['fully_contested']:,}\nclaimant {pct(dv['always_claimant_accuracy_fully_contested'])}", fc="#DCEBF5", ec=BLUE, fs=6)
        arrow(ax, cx + 0.12, 0.45, cx + 0.12, 0.40)
        wx = fl["Fully contested with a v2 extract"]
        box(ax, cx + 0.12, 0.165, 0.215, 0.14, f"With extract,\nparsed answer\n{wx['n']:,}\nclaimant {pct(wx['claimant_rate'])}", fc="#DCEBF5", ec=BLUE, fs=6)
        arrow(ax, cx + 0.12, 0.27, cx + 0.12, 0.235)
        ax.text(cx - 0.12, 0.43, "claimant wins 100%\nby construction", ha="center", va="top", fontsize=5.8, color=ORANGE)
    # panel b: always-claimant accuracy by stratum
    labels = ["All\nwinner-task", "Ex parte", "Decreed or\ndismissed", "Fully\ncontested"]
    keys = ["always_claimant_accuracy_winner_task", None, "always_claimant_accuracy_candidate", "always_claimant_accuracy_fully_contested"]
    x = range(len(labels))
    for i, (name, col) in enumerate((("H1", BLUE), ("H2", ORANGE))):
        dv = D["default_vs_contested"][name]
        vals = [dv[k] if k else 1.0 for k in keys]
        bx.bar([j + (i - 0.5) * 0.38 for j in x], [100 * v for v in vals], width=0.36, color=col, label=name)
        for j, v in zip(x, vals):
            bx.text(j + (i - 0.5) * 0.38, 100 * v + 1.2, f"{100 * v:.0f}", ha="center", fontsize=6)
    bx.set_xticks(list(x))
    bx.set_xticklabels(labels, fontsize=6.5)
    bx.set_ylim(0, 112)
    bx.set_ylabel("Always-claimant accuracy, %")
    bx.set_title("(b) Accuracy of 'claimant wins'", fontsize=8, loc="left")
    bx.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 1.16), ncol=2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"g_case_flow.{ext}", dpi=200)
    plt.close(fig)


def debt_nondebt():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.45), sharey=True)
    rows = []
    for name in ("H1", "H2", "H1+H2"):
        for key, lab in (("debt_recovery", "debt recovery"), ("non_debt", "non-debt")):
            rows.append((name, key, f"{name}, {lab}"))
    ypos = {r[2]: i for i, r in enumerate(reversed(rows))}
    for ax, (metric, ttl, xl) in zip(axes, (("mcc", "(a) MCC", "Sarvam prompt minus case type"), ("auroc", "(b) AUROC", "Sarvam prompt minus case type"))):
        for name, key, lab in rows:
            b = D["debt"][name][key]
            d, lo, hi = b[f"{metric}_diff"], *b[f"{metric}_diff_ci95"]
            col = GREY if name == "H1+H2" else (BLUE if name == "H1" else ORANGE)
            ax.errorbar(d, ypos[lab], xerr=[[d - lo], [hi - d]], fmt="o" if key == "non_debt" else "s", color=col, ms=4, lw=1.1, capsize=2)
        ax.axvline(0, color="#999999", lw=0.8, ls="--")
        ax.set_xlabel(xl)
        ax.set_title(ttl, fontsize=8, loc="left")
    axes[0].set_yticks([ypos[r[2]] for r in rows])
    axes[0].set_yticklabels([f"{r[2]} (n {D['debt'][r[0]][r[1]]['n']:,})" for r in rows], fontsize=6.5)
    fig.text(0.5, 0.005, "Case type is constant within each category, so its MCC is 0 on debt rows and near 0 on non-debt rows; bars are court-cluster 95% intervals.", ha="center", fontsize=6)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"g_debt_nondebt.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    case_flow()
    debt_nondebt()
    print("written", OUT)
