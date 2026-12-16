"""Rule-based approximation of the dev admission gate (docs/paper/PREREGISTRATION.md, entry 'H1 admission audit'; frozen before it is run on any case). DESCRIPTIVE ONLY.

The dev and test corpus was admitted by an LLM gate (scripts.source_district_court_judgments.build_case: genuine civil dispute, final merits decision, category in the list, description and outcome present).
This module approximates it with rules over the case TEXT; G4 and G5 are proxies, not equivalents. No LLM, no network, no outcome.
  G1 at least 200 characters
  G2 the v1 ending tag is not compromise, withdrawn or dismissed_default (the dev prescreen, exact)
  G4 'plaintiff' or 'defendant' appears and no criminal marker appears
  G5 the last 2,500 characters (the part the dev call also saw) hold no procedural-ruling marker
  G6 a v2 extract exists (a proxy for 'has a description and an outcome')
"""
from __future__ import annotations

import re

PRESCREEN_OUT = {"compromise", "withdrawn", "dismissed_default"}
CIVIL_TERMS = re.compile(r"\b(?:plaintiffs?|defendants?)\b", re.I)
CRIMINAL = re.compile(
    r"\baccused\b|\bconvict(?:ed|ion)?\b|\bacquit(?:ted|tal)?\b|\bsection\s*138\b|\bnegotiable\s+instruments?\s+act\b|\bcr\.?\s*p\.?\s*c\b|\bindian\s+penal\s+code\b|\bi\.?\s*p\.?\s*c\b", re.I)
PROCEDURAL = re.compile(
    r"\bleave\s+to\s+defend\b|\bremand(?:ed|ing)?\b|\bcondon(?:e|ed|ation)\b|\brestor(?:e|ed|ation)\s+of\s+the\s+(?:suit|case)\b|\bfresh\s+(?:hearing|trial|disposal)\b", re.I)
TAIL_CHARS = 2500


def gate_flags(text: str | None, v1: str | None, has_v2_extract: bool) -> dict:
    t = text or ""
    g1 = len(t.strip()) >= 200
    g2 = v1 not in PRESCREEN_OUT
    g4 = bool(CIVIL_TERMS.search(t)) and not CRIMINAL.search(t)
    g5 = not PROCEDURAL.search(t[-TAIL_CHARS:])
    g6 = bool(has_v2_extract)
    return {"G1": g1, "G2": g2, "G4": g4, "G5": g5, "G6": g6, "pass": g1 and g2 and g4 and g5 and g6}
