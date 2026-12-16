"""Ending-tag rule v2 (analysis-time, registered 12 Nov 2026; PREREGISTRATION.md changelog). The frozen v1 tags (scripts.source_district_court_judgments.classify_disposal)
are NOT changed; v2 is computed beside them, and which one is reported as the label is decided by the Sample A/R human labels (prereg section 2).

Changes from v1, and nothing else (all found in the dev diagnosis of 12 Nov 2026, backend/data_cache/paper1/diagnosis/TAG_RULE_V2.md):
  1. decreed vs dismissed is read from the OPERATIVE PARAGRAPH, not from anywhere in the judgment: the window from 400 characters before the last
     operative marker to 900 characters after it. Marker priority: the last "In the result"; else the last "doth order and decree" / "order and
     decree as follows"; else the last "Nature of Disposal"; else the last "Hence/Accordingly ... suit". The FIRST decree or dismissal wording after the
     marker decides ("decreed for Rs.8,00,000 against D1 ... the suit against D2 is dismissed" -> decreed; "doth order and decree as follows: the
     suit ... is hereby dismissed" -> dismissed). When no marker is found, the v1 decreed/dismissed answer is kept (counted as a fallback).
  2. "decree is (partly) passed", "preliminary/final decree ... passed" and a decree form ordering the defendant to pay count as decree wording.
  3. F.S. (full satisfaction) memo, "amount is settled", a mediator's agreement recorded -> compromise.
  4. dismissal for the plaintiff's absence or non-representation -> dismissed_default.
Unchanged from v1: the compromise / withdrawn / dismissed-for-default keywords and their 4,000-character tail, their precedence (compromise, withdrawn,
dismissed_default, then the winner), and the ex parte test (the word anywhere turns a decree into ex_parte_decreed).
"""
from __future__ import annotations

import re

from scripts.source_district_court_judgments import _DISPOSAL_RULES, _TAIL_FOR_DISPOSAL, classify_disposal

RULE_VERSION = "tag-v2 (12 Nov 2026)"
_LEAD_IN, _WINDOW = 400, 900
_MARKERS = (re.compile(r"in the result", re.I), re.compile(r"doth order and decree|order and decree as follows|order\W+and\W+d\s?e\s?c\s?r\s?e\s?e", re.I),
            re.compile(r"nature of disposal", re.I), re.compile(r"(?:hence|accordingly|resultantly),? (?:the )?suit", re.I))
_NEW_COMPROMISE = re.compile(r"\bf\.?\s?s\.?\s?memo|full satisfaction|amount is settled|mediat\w+ report|agreement is recorded|reached (?:an )?agreement before the mediator", re.I)
_NEW_DEFAULT = re.compile(r"plaintiffs? (?:called )?absent|no representation for (?:the )?plaintiffs?|for want of prosecution", re.I)
_DISMISS = re.compile(r"(?:suit|same|claim)s? (?:of the plaintiffs? )?(?:is|are|be and the same is|stands?) (?:hereby )?(?:dismissed|rejected)|dismiss(?:ed|es) the suit|\bdismissed (?:with|without) costs|\bsuit\b.{0,40}\bdismissed", re.I)
_DECREE = re.compile(r"(?<!order and )decreed(?! as follows)|decree is (?:partly )?passed|(?:preliminary|final) decree\b.{0,30}passed|passed a decree|decree for (?:rs|a sum|recovery)"
                     r"|do pay to the plaintiff|suit is allowed|exparte decree|ex parte decree", re.I)
_EX_PARTE = re.compile(r"ex[- ]?parte", re.I)


def operative_window(text: str) -> str | None:
    t = re.sub(r"\s+", " ", text or "")
    for rx in _MARKERS:
        hits = list(rx.finditer(t))
        if hits:
            s = hits[-1].start()
            return t[max(0, s - _LEAD_IN): s + _WINDOW], s - max(0, s - _LEAD_IN)
    return None


def _winner_from_window(win: str, marker_at: int) -> str | None:
    after = win[marker_at:]
    dis, dec = _DISMISS.search(after), _DECREE.search(after)
    if dis and dec:
        return "dismissed" if dis.end() < dec.end() else "decreed"      # compare where the VERB is ("suit ... dismissed" starts at "suit")
    return "dismissed" if dis else "decreed" if dec else None


def classify_disposal_v2(text: str, with_reason: bool = False):
    """One of: compromise, withdrawn, dismissed_default, ex_parte_decreed, decreed, dismissed, unknown. with_reason=True returns (tag, reason)."""
    t = re.sub(r"\s+", " ", text or "")
    tail = (text or "")[-_TAIL_FOR_DISPOSAL:]                      # v1's own tail (raw text), so v1 keywords fire exactly as in v1
    ow = operative_window(t)
    win = ow[0] if ow else tail
    out = None
    for name, rx, _tail_only in _DISPOSAL_RULES:                  # v1 keywords, v1 scope, v1 order; new keywords read from the operative window
        if rx.search(tail) or (name == "compromise" and _NEW_COMPROMISE.search(win)) or (name == "dismissed_default" and _NEW_DEFAULT.search(win)):
            out = (name, "keyword")
            break
    if out is None:
        w = _winner_from_window(*ow) if ow else None
        if w is None:
            v1 = classify_disposal(text or "")
            out = (v1, "fallback_v1_no_operative_wording")
        else:
            out = ("ex_parte_decreed" if w == "decreed" and _EX_PARTE.search(t) else w, "operative_window")
    return out if with_reason else out[0]
