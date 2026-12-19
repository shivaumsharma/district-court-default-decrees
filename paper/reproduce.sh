#!/bin/sh
# Rebuild what can be rebuilt from this repository alone (CPU only; no model call, no network, no case data).
#
#   sh paper/reproduce.sh          run from the repository root
#
# Needs: Python 3.11 or later with the packages in requirements.txt (matplotlib and numpy are enough for this script).
#
# What it does:
#   1. Rebuilds Figure 2 (paper/generated/figures/nondebt_swap.pdf and .png) from results/PAPER_V3_ANALYSES.md,
#      results/json/s1_analysis.json and results/json/r20_analysis.json.
#   2. Rebuilds Figure 1 (main_forest_mix_springer.pdf and .png) from paper/generated/tables/tab_headline_short.tex,
#      results/json/design_2x2.json and results/json/s1_analysis.json, if that table file is present.
#   3. Checks that the headline numbers quoted in the paper appear in the stored result reports.
#
# What it does NOT do: rebuild the tables or the statistics. Those need the case-level predictions and labels,
# which are not in this repository; they will come with the separate data package.
set -e
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
PY="${PYTHON:-python}"   # set PYTHON=python3 if your system calls it that
fail=0

echo "== Figure 2"
(cd "$ROOT/backend" && "$PY" -X utf8 -m scripts.paper_nondebt_figure) || { echo "FAIL Figure 2"; fail=1; }

echo "== Figure 1"
if [ -f "$ROOT/paper/generated/tables/tab_headline_short.tex" ]; then
  (cd "$ROOT/backend" && "$PY" -X utf8 -m scripts.paper_main_figure --springer) || { echo "FAIL Figure 1"; fail=1; }
else
  echo "SKIP Figure 1: paper/generated/tables/tab_headline_short.tex is not in this copy"
fi

echo "== headline numbers in the stored reports"
check() {  # $1 = file, $2 = text that must appear, $3 = what it is
  if grep -q -- "$2" "$1"; then echo "PASS $3"; else echo "FAIL $3 (not found in $1)"; fail=1; fi
}
check results/H2_ANALYSIS.md "difference -0.009 (-0.035 to +0.017), one-sided 95% upper +0.013" "pooled H1+H2: prompt minus case type -0.009, upper limit +0.013"
check results/H1_HELDOUT_APTS.md "difference -0.022 (-0.060 to +0.017)" "H1: prompt minus case type -0.022"
check results/H2_ANALYSIS.md "difference -0.003 (-0.035 to +0.032)" "H2: prompt minus case type -0.003"
check results/DOCKET_RESULT.md "94.8% (93.4 to 96.1)" "docket marks 94.8% contested"
check results/R18_RESULT.md "Z minus case type -0.213 (-0.278 to -0.148" "no case-type line: -0.213"
check results/H2_ANALYSIS.md "difference +0.159 (+0.068 to +0.266)" "non-debt rows, pooled: +0.159"
check results/FRONTIER_RESULT.md "A minus baseline -0.129 (-0.196 to -0.059)" "Nemotron 3 Ultra minus case type -0.129"
[ -f results/OPENROUTER_RESULT.md ] && check results/OPENROUTER_RESULT.md "minus case type -0.019 (-0.099 to +0.054)" "Gemini 4 Carbon minus case type -0.019"

exit $fail
