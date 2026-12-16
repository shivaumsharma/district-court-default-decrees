"""Row-set guard (A3, 30 Nov 2026 review): a paired comparison is only valid when every method is scored on exactly the same rows.

assert_same_rows({"case type": ids_a, "TF-IDF": ids_b, ...}) raises RowSetMismatch, with the sizes and a few example ids, when any two sets differ. It is called by the A3 and A1
audit scripts (audits/own/) before any metric is computed. It changes no number.
"""
from __future__ import annotations

from collections.abc import Iterable


class RowSetMismatch(AssertionError):
    """Raised when the compared methods are not scored on the same rows."""


def assert_same_rows(named: dict[str, Iterable], context: str = "") -> int:
    """Return the common size when every set is identical; otherwise raise RowSetMismatch."""
    sets = {k: set(v) for k, v in named.items()}
    if len(sets) < 2:
        return len(next(iter(sets.values()))) if sets else 0
    ref_name = next(iter(sets))
    ref = sets[ref_name]
    problems = []
    for k, s in sets.items():
        if s != ref:
            only_k, only_ref = sorted(s - ref), sorted(ref - s)
            problems.append(f"{k} ({len(s)}) vs {ref_name} ({len(ref)}): {len(only_k)} only in {k} (e.g. {only_k[:3]}), {len(only_ref)} only in {ref_name} (e.g. {only_ref[:3]})")
    if problems:
        raise RowSetMismatch((context + ": " if context else "") + "; ".join(problems))
    return len(ref)
