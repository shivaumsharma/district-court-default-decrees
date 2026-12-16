#!/bin/sh
# One-command rebuild of the short paper from stored results (CPU only; no model call, no network).
#
#   ./reproduce.sh            build the anonymous review PDF (main_short.pdf) and the named PDF (main_short_named.pdf) and run the checks below
#   ./reproduce.sh --tables   first regenerate the figures and tables of the short paper from the stored result files, then build
#
# Needs: MiKTeX or TeX Live on PATH (pdflatex, bibtex), Python 3 with the backend requirements, pdftotext (poppler) for the checks.
# What it does NOT do: it does not re-run any model, re-score H1/H2/S1, or touch the registered test split. The stored result files
# live in backend/data_cache/ (git-ignored, about 50 GB, not redistributed), so --tables works only on the author's machine.
# Checks (each prints PASS or FAIL): page count, undefined references, body ends on page 8, anonymity of the review PDF.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"
PDFLATEX="pdflatex -disable-installer -interaction=nonstopmode"

if [ "$1" = "--tables" ]; then
  echo "== regenerating tables and figures from stored results"
  (cd "$ROOT/backend" && python -X utf8 -m scripts.paper_v3_macros \
     && python -X utf8 -m scripts.paper_v3_tables2 \
     && python -X utf8 -m scripts.paper_round3_macros \
     && python -X utf8 -m scripts.paper_v3_figure \
     && python -X utf8 -m scripts.paper_main_figure)
  (cd "$ROOT" && python -X utf8 audits/own/g_selection_tables.py && python -X utf8 audits/own/g_figures.py && python -X utf8 audits/own/g_priorwork_figure.py)
fi

echo "== bibliography"
python clean_bib.py

build() {  # $1 = jobname (main_short or main_short_named)
  $PDFLATEX "$1.tex" >/dev/null 2>&1 || true
  bibtex "$1" >/dev/null 2>&1 || true
  $PDFLATEX "$1.tex" >/dev/null 2>&1 || true
  $PDFLATEX "$1.tex" >/dev/null 2>&1 || true
}
echo "== building main_short.pdf (anonymous) and main_short_named.pdf"
build main_short
build main_short_named

echo "== checks"
fail=0
pages=$(pdfinfo main_short.pdf | awk '/^Pages:/{print $2}')
[ "$pages" -ge 20 ] && echo "PASS pages: $pages" || { echo "FAIL pages: $pages"; fail=1; }
undef=$(grep -c "undefined" main_short.log || true)
[ "$undef" = "0" ] && echo "PASS no undefined references" || { echo "FAIL undefined references: $undef"; fail=1; }
# body must end on page 8: the last words of the Conclusion must be on page 8 or earlier
endp=$(for p in 7 8 9 10; do pdftotext -f $p -l $p main_short.pdf - 2>/dev/null | tr '
' ' ' | grep -q "first thing to fix" && echo $p && break; done)
[ -n "$endp" ] && [ "$endp" -le 8 ] && echo "PASS Conclusion ends on page $endp (limit 8)" || { echo "FAIL Conclusion ends on page ${endp:-?} (limit 8)"; fail=1; }
anon=$(pdftotext main_short.pdf - | grep -c -i "shivaum\|manipal\|diginyaya\|shivaumsharma" || true)
[ "$anon" = "0" ] && echo "PASS anonymity: no name, institution, GitHub user or DigiNyaya in main_short.pdf" || { echo "FAIL anonymity: $anon matching lines"; fail=1; }
python length_check.py acl || fail=1      # length budget (LENGTH_BUDGET.txt): the paper may not grow between iterations
python -E ../sync_drafts.py   # copy the current PDFs into drafts/ (one file per paper)
exit $fail
