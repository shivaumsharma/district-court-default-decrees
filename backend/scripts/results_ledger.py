"""Append-only ledger of every number that may reach the paper: value, script, commit, input file, model, date.

`record(...)` appends one row to docs/paper/RESULTS_LEDGER.md. The commit is the HEAD at the moment of the call and `dirty` is flagged when tracked files have uncommitted changes, so a
number produced from uncommitted code is visibly marked as such. Nothing is ever edited in place: a corrected number is a new row that names the row it supersedes.
"""
from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path

LEDGER = Path(__file__).resolve().parent.parent.parent / "docs" / "paper" / "RESULTS_LEDGER.md"
HEADER = ("# Results ledger\n\nEvery number that may appear in the paper: value, producing script, commit, input file, model, date. Append-only; a corrected number is a new row that names the row\n"
          "it supersedes. `dirty` after a commit means tracked files had uncommitted changes when the number was produced. Labels: **disposal-field label** = the court's own disposal field\n"
          "(pending validation); **tag-based** = from the keyword ending tag (pending validation); **dev** = development split only (no test split has ever been scored).\n\n"
          "| # | Quantity | Value | Script | Commit | Input | Model(s) | Date | Notes |\n|---|---|---|---|---|---|---|---|---|\n")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=LEDGER.parent, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def commit_id() -> str:
    c = _git("rev-parse", "--short", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    return c + (" dirty" if dirty else "")


def record(quantity: str, value: str, script: str, input_file: str, models: str, notes: str = "", ledger: Path = LEDGER) -> int:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    if not ledger.exists():
        ledger.write_text(HEADER, encoding="utf-8")
    text = ledger.read_text(encoding="utf-8")
    n = sum(1 for ln in text.splitlines() if ln.startswith("| ") and ln.split("|")[1].strip().isdigit()) + 1
    esc = lambda s: str(s).replace("|", "/").replace("\n", " ")  # noqa: E731
    row = f"| {n} | {esc(quantity)} | {esc(value)} | `{esc(script)}` | {commit_id()} | `{esc(input_file)}` | {esc(models)} | {datetime.now(timezone.utc):%Y-%m-%d} | {esc(notes)} |\n"
    ledger.write_text(text + row, encoding="utf-8")
    return n
