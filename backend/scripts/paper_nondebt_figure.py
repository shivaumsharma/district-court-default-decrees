"""Springer paper, Section 5.4 figure (supervisor review, Dec 2026). CPU only; every number is read from stored results.

(a) Claimant win rate by suit type on fully contested rows, dev and H1 (debt recovery against property), read from the category-count lines
    of docs/paper/PAPER_V3_ANALYSES.md (written by scripts.paper_v3_analyses).
(b) Non-debt fully contested rows: prompt MCC minus case-type MCC for H1, H2 and pooled, unswapped (frozen prompt) vs party-swapped (S1,
    data_cache/paper1/swap_nondebt/s1_analysis.json) vs no-line party-swapped (R20, data_cache/paper1/r20/r20_analysis.json), with the
    paired court-cluster 95% intervals and the +-0.05 band.

  python -X utf8 -m scripts.paper_nondebt_figure     (from backend/)   Output: research/paper/generated/figures/nondebt_swap.pdf and .png
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# Paths are for this public repository: aggregate inputs live in results/, outputs go to paper/generated/figures/.
RES = ROOT / "results"
OUT = ROOT / "paper" / "generated" / "figures"
V3 = RES / "PAPER_V3_ANALYSES.md"
plt.rcParams.update({"font.family": "serif", "font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, RED, PURPLE = "#0072B2", "#D55E00", "#009E73", "#CC0000", "#7B3294"


def win_rates() -> dict:
    out = {}
    txt = V3.read_text(encoding="utf-8")
    for setname, head in (("Dev", "Category counts on the dev fully contested rows:"), ("H1", "Category counts on the H1 answered fully contested rows:")):
        line = next(ln for ln in txt.splitlines() if ln.startswith(head))
        for cat, key in (("Debt recovery", "small_claims_debt_recovery"), ("Property", "property_neighbor_disputes")):
            m = re.search(key + r" n=(\d+) claimant ([\d.]+)%", line)
            out[(setname, cat)] = (int(m.group(1)), float(m.group(2)))
    return out


def main() -> int:
    w = win_rates()
    s1 = json.loads((RES / "json" / "s1_analysis.json").read_text(encoding="utf-8"))
    r20 = json.loads((RES / "json" / "r20_analysis.json").read_text(encoding="utf-8"))["swap_no_hint"]
    fig = plt.figure(figsize=(10.5, 4.2))
    a = fig.add_axes([0.06, 0.22, 0.30, 0.66])
    b = fig.add_axes([0.50, 0.22, 0.40, 0.66])
    # (a)
    xs = [0, 1, 3, 4]
    keys = [("Dev", "Debt recovery"), ("Dev", "Property"), ("H1", "Debt recovery"), ("H1", "Property")]
    for x, k in zip(xs, keys):
        n, r = w[k]
        col = BLUE if k[1] == "Debt recovery" else ORANGE
        a.bar(x, r, color=col, width=0.8, label=k[1] if k[0] == "Dev" else None)
        a.text(x, r + 1.5, f"{r:.1f}%\n(n {n:,})", ha="center", va="bottom", fontsize=9.2)
    a.set_xticks([0.5, 3.5])
    a.set_xticklabels(["Development", "H1"], fontsize=10.8)
    a.set_ylim(0, 118)
    a.set_yticks([0, 25, 50, 75, 100])
    a.set_ylabel("claimant win rate, %", fontsize=10.8)
    a.set_title("(a) Claimant win rate by suit type", fontsize=12.2, pad=8)
    a.legend(fontsize=9.5, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.04), ncol=2)
    # (b)
    arms = [("Unswapped (frozen prompt)", lambda s: s1[s]["unswapped_minus_case_type"], GREEN, "o"),
            ("Party-swapped (S1)", lambda s: s1[s]["swapped_minus_case_type"], RED, "D"),
            ("No line, party-swapped (R20)", lambda s: r20[s]["swapped_minus_case_type"], PURPLE, "s")]
    sets = [("H1 (n 193)", "H1"), ("H2 (n 384)", "H2"), ("H1+H2 (n 577)", "pooled")]
    b.axvspan(-0.05, 0.05, color="0.92", zorder=0)
    b.axvline(0, color="0.2", lw=0.8, zorder=1)
    y, ticks, labs = 0.0, [], []
    for slab, skey in reversed(sets):
        for j, (alab, get, col, mk) in enumerate(reversed(arms)):
            d = get(skey)
            yy = y + j * 0.28
            b.plot(d["ci95"], [yy, yy], color=col, lw=1.8, zorder=3)
            b.plot([d["diff"]], [yy], marker=mk, ms=5, color=col, zorder=4, label=alab if skey == "pooled" else None)
            b.text(1.02, yy, f"{d['diff']:+.3f} ({d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f})".replace("-", "−"), transform=b.get_yaxis_transform(), ha="left", va="center", fontsize=8.6, clip_on=False)
        ticks.append(y + 0.28)
        labs.append(slab)
        y += 1.2
    b.set_yticks(ticks)
    b.set_yticklabels(labs, fontsize=10.5)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_xlim(-0.40, 0.40)
    b.set_xlabel("prompt MCC minus case-type MCC, non-debt rows (95% interval)", fontsize=10.5)
    b.set_title("(b) Non-debt rows: prompt minus case type, unswapped and swapped", fontsize=11.5, pad=8)
    h, l = b.get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], fontsize=9.2, frameon=False, loc="lower center", bbox_to_anchor=(0.70, -0.06), ncol=3)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "nondebt_swap.pdf", bbox_inches="tight")
    fig.savefig(OUT / "nondebt_swap.png", dpi=170, bbox_inches="tight")
    print("win rates:", {f"{k[0]} {k[1]}": v for k, v in w.items()})
    for _l, get, _c, _m in arms:
        print(_l, {s: round(get(s)["diff"], 3) for _x, s in sets})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
