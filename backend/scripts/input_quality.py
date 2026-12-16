"""Analysis-time input-quality filter (registered 12 Nov 2026; PREREGISTRATION.md changelog). Applies to ALL systems; no prediction is re-run.

A case is FACT-FREE when its source judgment is one of two document types that carry no pleadings, issues or evidence:
  * an eCourts "Daily Status" record (the phrase "Daily Status" in the first 600 characters), or
  * a short order: fewer than SHORT_ORDER_MAX_CHARS characters after collapsing whitespace (or no cached text).

The threshold comes from the DEV document-type distribution only, never from accuracy or outcome (backend/data_cache/paper1/diagnosis/INPUT_QUALITY.md):
in every 0.1-wide log10-length band below 10**3.35 characters at most 1.5% of dev judgments frame issues or points for determination, while the
share rises to 10% at 10**3.4, 31% at 10**3.5 and 59% at 10**3.6. The cut is the upper edge of the last band under 5%: 10**3.35 = 2,239 characters.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

SHORT_ORDER_MAX_CHARS = 2239          # exclusive upper bound: len < 2239 is a short order
RULE_VERSION = "input-quality-v1 (12 Nov 2026)"
DATA = Path(__file__).resolve().parent.parent / "data_cache"


def doc_text(case: dict, cache_dir: Path = DATA / "indiankanoon") -> str:
    p = cache_dir / f"{(case.get('source') or {}).get('docid')}.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("doc") or ""
    except (OSError, ValueError):
        return ""


def doc_type(text: str) -> str:
    """'daily_status' | 'short_order' | 'judgment'."""
    t = re.sub(r"\s+", " ", text or "")
    if "Daily Status" in t[:600]:
        return "daily_status"
    if len(t) < SHORT_ORDER_MAX_CHARS:
        return "short_order"
    return "judgment"


def is_fact_free(text: str) -> bool:
    return doc_type(text) != "judgment"
