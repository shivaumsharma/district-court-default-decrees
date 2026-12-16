"""Extractive input builder (Paper 1 redesign). PREPARED, NOT RUN on the district corpus. No paid API call happens unless `--allow-llm --yes` is given.

Why: inputs built by an LLM from the judgment (descriptions "written" by a model that has read the decision) can carry the outcome in. Here the model input is the RAW text of the judgment cut BEFORE the court's
discussion and findings: plaint averments, written statement, issues framed and evidence are kept verbatim; nothing is paraphrased or rewritten.

Method per case, logged in the output (`method`):
  rule            the earliest structural boundary (heading or phrase) that opens the court's reasoning or result, found by regular expression:
                  tier 1 (always cuts): "in the result", findings / finding on issue(s) / discussion headings, "issue no. N ... in the affirmative/negative", "final order", the following order,
                        "I hold that", "I answer the point", and Telugu-transliterated headings for judgment / finding (theerpu, tirpu, nirnayam). The Telugu variants come from general knowledge
                        of Andhra / Telangana judgments, NOT from this corpus (not available in the cloud session): the coverage report on the laptop shows how many cases each marker cut, and
                        `--markers-extra FILE` (one regex per line, tier 1) adds markers without code changes.
                  tier 2 (cuts only when no tier-1 marker exists, and only if evidence has already appeared before it): "points for determination" / "points for consideration" / "reasons" headings.
  span_selection  only when no rule marker is found AND `--allow-llm --yes` is given: the LLM sees the judgment as numbered paragraphs and returns paragraph ranges to KEEP (plaint, written statement,
                  issues, evidence); the kept text is rebuilt from the raw paragraphs and checked for exact string match against the raw text. The model never writes text.
  failed          no marker, and no (valid) span selection. The case gets NO extractive input and is counted; it is never padded with the full text.
After either method, a safety pass cuts at the first outcome-language pattern (decisive marker or strong outcome phrase) if one survived, and says so (`outcome_regex_trim`).

Outputs (in --out): extractive_inputs.jsonl (one line per case: case_id, ending, method, marker, kept/total characters, flags for issues framed and evidence, sha256 of the text, the text),
coverage_report.json and COVERAGE.md (how many cases by rule / span selection / failed, by ending tag and by marker), then
  audit-sheet        100 inputs stratified by ending tag, for HUMAN review: "does this input reveal the outcome? yes/no, where". The ending tag is NOT on the sheet (key in a separate file).
                     No AI labels anything; the author reads them.
  audit-score        reads the filled sheet: share revealing the outcome overall and by ending tag, exact Clopper-Pearson intervals.
  positive-control   inputs that DELIBERATELY include post-decision text (the final operative part, or everything after the cut), to show the harness detects leakage when it is there.

Run (from backend/, on the laptop with the corpus):
  python -m scripts.extractive_inputs build --predictions data_cache/paper1/district_dev/predictions.json --cases data_cache/eval_judgments_with_signals.json --out data_cache/paper1/extractive
  python -m scripts.extractive_inputs audit-sheet --out data_cache/paper1/extractive --n 100       # then give annotation/extractive_leak_audit.csv to the human reviewer
  python -m scripts.extractive_inputs audit-score --sheet annotation/extractive_leak_audit.csv --key data_cache/paper1/extractive/leak_audit_key.json
  python -m scripts.extractive_inputs positive-control --out data_cache/paper1/extractive
  # optional, PAID (Sarvam): span selection for the cases the rules could not cut
  python -m scripts.extractive_inputs build ... --allow-llm --yes
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")

SEED = 20261111
MIN_KEEP = 800            # a boundary earlier than this is ignored (headings in the caption)
MIN_INPUT = 600           # shorter than this after the cut: not a usable input
_I = re.I | re.M

# tier 1: openers of reasoning / result. (name, regex). Heading patterns are anchored to the start of a line.
TIER1 = [
    ("in the result", r"\bin\s+the\s+result\b"),
    ("in the light of the above", r"\bin\s+the\s+light\s+of\s+(?:the\s+)?(?:above|foregoing|aforesaid)\b"),
    ("findings heading", r"^\s*(?:\(?\d+[\.\)]\s*)?(?:findings?|finding\s+on\s+issues?|findings\s+on\s+issues?|as\s+to\s+(?:the\s+)?issues?|discussion(?:\s+and\s+findings?)?|decision\s+on\s+issues?)\s*[:\-\.]?\s*$"),
    ("issue answered", r"\b(?:issue|point)s?\s+no\.?\s*\d+(?:\s*(?:to|&|and)\s*\d+)?\s*[:\-]?\s*(?:is\s+)?(?:held\s+)?(?:in\s+the\s+)?(?:affirmative|negative|answered)\b"),
    ("issue heading with reasoning", r"^\s*(?:issue|point)s?\s+no\.?\s*\d+\s*[:\-\.]\s*$"),
    ("final order", r"^\s*(?:final\s+)?(?:order|judg(?:e)?ment|decree)\s*[:\-]\s*\S|\bthe\s+following\s+(?:order|judg(?:e)?ment)\b"),
    ("i hold", r"\bi\s+(?:therefore\s+)?(?:hold|answer|find|conclude)\s+(?:that|the\s+(?:point|issue))\b"),
    ("operative", r"\b(?:suit|appeal|petition|complaint|claim|application)\s+(?:is|stands)\s+(?:hereby\s+)?(?:decreed|dismissed|allowed|disposed)\b"),
    ("telugu: judgment heading", r"^\s*(?:th?ee?r{1,2}pu|ti{1,2}r{1,2}pu|tharpu|nirnayam|nirnaya)\s*[:\-\.]?\s*$"),
    ("telugu: finding", r"\b(?:th?ee?r{1,2}pu|nirnayam)\b\s*(?:ichchen|ichhina|ichchinadi)"),
]
# tier 2: opens a list of points (may be the issues themselves, before the evidence)
TIER2 = [
    ("points for determination", r"^\s*(?:\(?\d+[\.\)]\s*)?points?\s+for\s+(?:determination|consideration)\b"),
    ("reasons heading", r"^\s*(?:\(?\d+[\.\)]\s*)?(?:reasons?|reasoning|consideration|analysis)\s*[:\-\.]?\s*$"),
]
EVIDENCE = re.compile(r"\bP\.?\s?W\.?\s?-?\s?\d+\b|\bD\.?\s?W\.?\s?-?\s?\d+\b|\bEx\.?\s?[A-Z]\.?\s?-?\s?\d+|\bexhibit\b|\bevidence\b|\bsakshi", re.I)
ISSUES = re.compile(r"\bissues?\s+(?:framed|settled)\b|\bfollowing\s+(?:issues|points)\b|\bpoints?\s+for\s+determination\b|\bissues?\s*:", re.I)
PLAINT = re.compile(r"\bplaint\b|\bplaintiff\b|\bpetition\b|\bvadi\b", re.I)
WS = re.compile(r"\bwritten\s+statement\b|\bcounter\b|\bprativadi\b", re.I)
# outcome language that must not survive in the input (decisive markers of build_leakage_free_control plus strong outcome phrases)
OUTCOME = [(n, re.compile(rx, re.I)) for n, rx in [
    ("decreed", r"\b(?:suit|claim|petition|complaint)\s+(?:is|stands|was)\s+(?:hereby\s+)?(?:decreed|dismissed|allowed)\b|\bdecreed\s+(?:with|without)\s+costs\b|\bdismissed\s+(?:with|without)\s+costs\b"),
    ("directed to pay", r"\b(?:defendants?|respondents?)\s+(?:is|are|shall\s+be)\s+(?:hereby\s+)?(?:directed|ordered|liable)\s+to\s+pay\b"),
    ("ex parte decree", r"\bex[\s\-]?parte\s+(?:decree|judg(?:e)?ment)\b|\bdecreed\s+ex[\s\-]?parte\b"),
    ("result phrase", r"\bin\s+the\s+result\b"),
    ("claimant fails", r"\bplaintiff\s+(?:has\s+)?(?:failed\s+to\s+prove|is\s+entitled\s+to\s+(?:a\s+)?decree)\b"),
]]


def _compile(extra_file: str | None):
    t1 = [(n, re.compile(rx, _I)) for n, rx in TIER1]
    if extra_file:
        for i, ln in enumerate(Path(extra_file).read_text(encoding="utf-8").splitlines()):
            if ln.strip() and not ln.startswith("#"):
                t1.append((f"extra:{i}", re.compile(ln.strip(), _I)))
    return t1, [(n, re.compile(rx, _I)) for n, rx in TIER2]


def rule_cut(raw: str, extra_file: str | None = None) -> dict | None:
    """The earliest tier-1 boundary at or after MIN_KEEP; else the earliest tier-2 boundary that follows evidence. None when neither exists."""
    t1, t2 = _compile(extra_file)
    best = None
    for name, rx in t1:
        m = rx.search(raw, MIN_KEEP)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    if best is None:
        for name, rx in t2:
            for m in rx.finditer(raw, MIN_KEEP):
                if EVIDENCE.search(raw[: m.start()]):
                    if best is None or m.start() < best[0]:
                        best = (m.start(), name)
                    break
    return {"pos": best[0], "marker": best[1]} if best else None


def outcome_trim(text: str) -> tuple[str, str | None]:
    """Cut at the first surviving outcome-language pattern; returns (text, pattern name or None)."""
    first = None
    for name, rx in OUTCOME:
        m = rx.search(text, MIN_KEEP // 2)
        if m and (first is None or m.start() < first[0]):
            first = (m.start(), name)
    if first is None:
        return text, None
    return text[: first[0]].rstrip(), first[1]


CHUNK_CHARS = 400       # sentence-chunk size when the text has no line structure (the cached district judgments are single-line text); = span_prompt's per-unit cap, so no unit is truncated


def sentence_chunks(raw: str, max_chars: int = CHUNK_CHARS) -> list[tuple[int, int]]:
    """(start, end) offsets of consecutive sentence groups of at most max_chars (a longer sentence is split at max_chars). Gap-free over the text except whitespace,
    so the kept text is always an exact slice of the raw text."""
    bounds = [m.end() for m in re.finditer(r"[.!?;:](?=\s)", raw)] + [len(raw)]
    out, start = [], 0
    while start < len(raw) and raw[start].isspace():
        start += 1
    end = start
    for b in bounds:
        if b <= start:
            continue
        if b - start <= max_chars:
            end = b
            continue
        if end > start:
            out.append((start, end))
            start = end
            while start < len(raw) and raw[start].isspace():
                start += 1
        while b - start > max_chars:                 # one sentence longer than the chunk size: hard split
            out.append((start, start + max_chars))
            start += max_chars
        end = b
    if end > start:
        out.append((start, end))
    return [(a, b) for a, b in out if raw[a:b].strip()]


def paragraphs(raw: str) -> list[tuple[int, int]]:
    """(start, end) offsets of non-empty paragraphs (blank-line separated; single-newline text falls back to lines; text with no line structure, i.e. 3 or fewer
    lines, falls back to sentence chunks of at most CHUNK_CHARS, added 13 Nov 2026 because the district judgments are cached as single-line text)."""
    parts = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", raw)]
    if len(parts) > 3:
        return parts
    lines = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", raw)]
    return lines if len(lines) > 3 else sentence_chunks(raw)


def span_prompt(raw: str, paras: list[tuple[int, int]], max_chars: int = 400) -> str:
    lines = [f"[{i}] {raw[a:b].strip()[:max_chars]}" for i, (a, b) in enumerate(paras)]
    return ("Below is an Indian civil judgment split into numbered paragraphs. Select the paragraphs to KEEP: the plaint averments, the written statement, the issues framed, and the evidence "
            "(witness depositions and documents). Do NOT keep any paragraph in which the court discusses the evidence, gives findings, reasons, or the result or order. Return JSON only: "
            '{"keep": [[first_index, last_index], ...]} using paragraph indices, in order. Do not write any text of your own.\n\n' + "\n".join(lines))


def span_select(raw: str, llm_fn, max_paragraphs: int = 400) -> dict | None:
    """llm_fn(prompt) -> dict | None. Rebuilds the input from the raw paragraphs; the exact-match check is applied to the rebuilt text, so any drift is a failure, never a repair."""
    paras = paragraphs(raw)
    if not paras or len(paras) > max_paragraphs:
        return None
    got = llm_fn(span_prompt(raw, paras))
    keep = got.get("keep") if isinstance(got, dict) else None
    if not isinstance(keep, list) or not keep:
        return None
    pieces, last = [], -1
    for r in keep:
        if not (isinstance(r, (list, tuple)) and len(r) == 2 and all(isinstance(x, int) for x in r)):
            return None
        a, b = r
        if not (0 <= a <= b < len(paras)) or a <= last:
            return None
        pieces.append(raw[paras[a][0]: paras[b][1]])
        last = b
    text = "\n\n".join(pieces)
    if not all(p in raw for p in pieces):                       # exact string match against the raw text (true by construction; checked so a future edit cannot break it silently)
        return None
    return {"text": text, "ranges": keep, "end_pos": paras[keep[-1][1]][1]}


def build_one(case_id: str, raw: str | None, ending: str | None, llm_fn=None, extra_file: str | None = None) -> dict:
    rec = {"case_id": case_id, "ending": ending, "method": "failed", "marker": None, "total_chars": len(raw or ""), "kept_chars": 0, "outcome_regex_trim": None, "text": None}
    if not raw or len(raw) < MIN_KEEP:
        rec["reason"] = "no raw text" if not raw else "raw text too short"
        return rec
    cut = rule_cut(raw, extra_file)
    if cut:
        text, method, marker = raw[: cut["pos"]].strip(), "rule", cut["marker"]
    elif llm_fn is not None:
        sel = span_select(raw, llm_fn)
        if sel is None:
            rec["reason"] = "span selection invalid or empty"
            return rec
        text, method, marker = sel["text"], "span_selection", "llm paragraphs"
    else:
        rec["reason"] = "no structural marker and span selection not enabled"
        return rec
    text, trim = outcome_trim(text)
    if len(text) < MIN_INPUT:
        rec["reason"] = f"input shorter than {MIN_INPUT} characters after the cut"
        return rec
    rec.update({"method": method, "marker": marker, "kept_chars": len(text), "outcome_regex_trim": trim, "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
                "has_issues": bool(ISSUES.search(text)), "has_evidence": bool(EVIDENCE.search(text)), "has_plaint": bool(PLAINT.search(text)), "has_written_statement": bool(WS.search(text))})
    return rec


# ------------------------------------------------------------------ cut rule v2 (14 Nov 2026)
# Why: the v1 heading markers are line-anchored (^...$) but the cached district judgments are single-line text, so only inline phrases matched, and the earliest
# of those ("in the result", "issue ... answered", "I hold", the operative order) lies INSIDE or AFTER the court's reasoning: v1 extracts kept a median 84-87% of the
# judgment and carried outcome language. v2 cuts at the START of the discussion with inline (unanchored) markers, and EXCLUDES a case (never cuts late) when no
# clean boundary exists or reasoning / outcome language survives before it.
CUT_RULE_V2 = "discussion-start-v2 (14 Nov 2026)"
_EV_NEEDED = {"point(s) for determination", "issue/point heading", "inline heading", "issues for consideration", "now the point is"}
START_V2 = [(n, re.compile(rx, re.I)) for n, rx in [
    ("heard", r"\bheard\s+(?:both\s+(?:sides|parties|the\s+counsel)|the\s+(?:learned\s+)?(?:counsel|advocates?|arguments?)|(?:the\s+)?arguments?|(?:the\s+)?(?:learned\s+)?counsel)\b"),
    ("point(s) for determination", r"\bpoints?\s+(?:that\s+arises?\s+)?for\s+(?:determination|consideration)\b"),
    ("issues for consideration", r"\bissues?\s+(?:that\s+arises?\s+)?for\s+(?:determination|consideration)\b"),
    ("now the point is", r"\bnow\s+the\s+(?:points?|questions?|issues?)\s+(?:for\s+consideration\s+|that\s+arises?\s+)?(?:is|are|to\s+be)\b"),
    ("issue/point heading", r"\b(?:issues?|points?)\s*(?:no[s]?\.?\s*)?\d+(?:\s*(?:to|&|and|,)\s*\d+)*\s*:"),
    ("inline heading", r"\b(?:FINDINGS?|DISCUSSION|REASONS?|POINTS?|ANALYSIS|CONSIDERATION)\b\s*(?:ON\s+(?:THE\s+)?(?:ISSUES?|POINTS?)\s*)?[:\-]"),
    ("i have perused", r"\bI\s+have\s+(?:carefully\s+|also\s+)?(?:perused|gone\s+through|considered|scrutini[sz]ed|heard)\b"),
    ("perusal of the record", r"\b(?:careful\s+)?perusal\s+of\s+the\s+(?:record|evidence|material|documents|oral|pleadings)\b"),
    ("counsel argued", r"\b(?:learned\s+)?(?:counsel|advocate)\s+(?:appearing\s+)?for\s+the\s+(?:plaintiffs?|defendants?|petitioners?|respondents?)\s+(?:has\s+)?(?:contended|argued|submitted|vehemently|urged)\b"),
    ("in view of the above", r"\bin\s+(?:view|the\s+light)\s+of\s+(?:the\s+|my\s+)?(?:above|foregoing|aforesaid)\b"),
]]
# reasoning or outcome language: if any occurs BEFORE the chosen boundary, the boundary is not clean and the case is excluded
GUARD_V2 = [(n, re.compile(rx, re.I)) for n, rx in [
    ("answered", r"\b(?:is|are|stands?)\s+(?:accordingly\s+)?answered\b|\banswered\s+(?:in\s+favou?r|against|in\s+the\s+(?:affirmative|negative))\b"),
    ("in the affirmative/negative", r"\bin\s+the\s+(?:affirmative|negative)\b"),
    ("failed to prove", r"\b(?:plaintiffs?|defendants?|petitioners?|respondents?)\s+(?:has|have|had)?\s*(?:miserably\s+|utterly\s+)?failed\s+to\s+(?:prove|establish|substantiate)\b"),
    ("has proved", r"\b(?:plaintiffs?|defendants?)\s+(?:has|have)\s+(?:successfully\s+|clearly\s+)?(?:proved|established)\b"),
    ("i hold", r"\bI\s+(?:therefore\s+|am\s+of\s+the\s+(?:considered\s+)?(?:view|opinion)\s+that|hold|find|conclude|answer)\b"),
    ("court holds", r"\bthis\s+court\s+(?:holds|finds|is\s+of\s+the\s+(?:considered\s+)?(?:view|opinion)|is\s+inclined)\b"),
    ("in the result", r"\bin\s+the\s+result\b"),
    # "is/stands" only: "the earlier suit WAS decreed" is history, and a prayer ("the suit is liable to be / may be dismissed with costs") is a pleading, not an order
    ("operative", r"\b(?:suit|claim|petition|complaint|application)\s+(?:is|stands)\s+(?:hereby\s+|accordingly\s+)?(?:decreed|dismissed|allowed|partly\s+decreed)\b"),
    ("costs order", r"\b(?:is|stands|hereby|accordingly)\s+(?:decreed|dismissed)\s+(?:with|without)\s+(?:costs|exemplary)\b"),
    ("directed to pay", r"\b(?:defendants?|respondents?)\s+(?:is|are|shall\s+be)\s+(?:hereby\s+)?(?:directed|ordered)\s+to\s+pay\b"),
    ("ex parte decree", r"\bex[\s\-]?parte\s+(?:decree|judg(?:e)?ment)\b|\bdecreed\s+ex[\s\-]?parte\b"),
    ("entitled to a decree", r"\bplaintiffs?\s+(?:is|are)\s+(?:not\s+)?entitled\s+to\s+(?:a\s+)?decree\b"),
    # some documents open with the decree form itself ("this court doth order and decree ... the suit be and the same is hereby partly decreed")
    ("decree form", r"\bdoth\s+order\s+and\s+decree\b|\bbe\s+and\s+the\s+same\s+is\s+hereby\b|\bhereby\s+(?:partly\s+)?(?:decreed|dismissed)\b"),
]]


def guard_hit(text: str) -> str | None:
    for name, rx in GUARD_V2:
        if rx.search(text):
            return name
    return None


def discussion_cut(raw: str) -> dict:
    """v2: the earliest discussion-start marker at or after MIN_KEEP (list-type markers only after evidence has appeared). Returns {"pos", "marker"} or {"reason"}."""
    best = None
    for name, rx in START_V2:
        for m in rx.finditer(raw, MIN_KEEP):
            if name in _EV_NEEDED and not EVIDENCE.search(raw[: m.start()]):
                continue
            if best is None or m.start() < best[0]:
                best = (m.start(), name)
            break
    if best is None:
        return {"reason": "no discussion-start marker"}
    hit = guard_hit(raw[: best[0]])
    if hit:
        return {"reason": f"reasoning or outcome language before the boundary ({hit})"}
    return {"pos": best[0], "marker": best[1]}


def build_one_v2(case_id: str, raw: str | None, ending: str | None, prior: dict | None = None) -> dict:
    """Cut rule v2. `prior` = the case's v1 record: a VERIFIED span selection from it is reused (no new call) when v2 finds no clean boundary and the selected text passes the guard."""
    rec = {"case_id": case_id, "ending": ending, "method": "failed", "marker": None, "total_chars": len(raw or ""), "kept_chars": 0, "rule": CUT_RULE_V2, "text": None,
           "outcome_regex_trim": None}
    if not raw or len(raw) < MIN_KEEP:
        rec["reason"] = "no raw text" if not raw else "raw text too short"
        return rec
    cut = discussion_cut(raw)
    if "pos" in cut:
        text, method, marker = raw[: cut["pos"]].strip(), "rule", cut["marker"]
    elif prior and prior.get("method") == "span_selection" and prior.get("text") and not guard_hit(prior["text"]):
        text, method, marker = prior["text"], "span_selection", "llm paragraphs (v1 call, reused)"
    else:
        rec["reason"] = cut["reason"]
        return rec
    if len(text) < MIN_INPUT:
        rec["reason"] = f"input shorter than {MIN_INPUT} characters after the cut"
        return rec
    rec.update({"method": method, "marker": marker, "kept_chars": len(text), "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
                "has_issues": bool(ISSUES.search(text)), "has_evidence": bool(EVIDENCE.search(text)), "has_plaint": bool(PLAINT.search(text)), "has_written_statement": bool(WS.search(text))})
    return rec


def coverage(recs: list[dict]) -> dict:
    n = len(recs)
    by_m = collections.Counter(r["method"] for r in recs)
    ok = [r for r in recs if r["text"]]
    by_end = collections.defaultdict(collections.Counter)
    for r in recs:
        by_end[str(r["ending"])][r["method"]] += 1
    share_cut = (by_m["rule"] + by_m["span_selection"]) / n if n else None
    return {"n": n, "by_method": dict(by_m), "share_cut": share_cut, "meets_coverage_85": (share_cut >= 0.85) if share_cut is not None else None, "share_rule": by_m["rule"] / n if n else None, "share_span_selection": by_m["span_selection"] / n if n else None, "share_failed": by_m["failed"] / n if n else None,
            "by_ending": {k: dict(v) for k, v in by_end.items()}, "by_marker": dict(collections.Counter(r["marker"] for r in ok)),
            "failure_reasons": dict(collections.Counter(r.get("reason") for r in recs if r["method"] == "failed")),
            "outcome_regex_trimmed": sum(1 for r in ok if r["outcome_regex_trim"]), "mean_kept_fraction": (sum(r["kept_chars"] / r["total_chars"] for r in ok) / len(ok)) if ok else None,
            "share_with_issues": sum(r["has_issues"] for r in ok) / len(ok) if ok else None, "share_with_evidence": sum(r["has_evidence"] for r in ok) / len(ok) if ok else None,
            "share_with_plaint": sum(r["has_plaint"] for r in ok) / len(ok) if ok else None, "share_with_written_statement": sum(r["has_written_statement"] for r in ok) / len(ok) if ok else None}


def coverage_md(c: dict) -> str:
    p = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    L = ["# Extractive input coverage", "", f"Registration condition 1 (>= 85% cut by rule or verified span selection): **{'MET' if c['meets_coverage_85'] else 'NOT MET'}** ({p(c['share_cut'])}). Cases {c['n']}: cut by rule {c['by_method'].get('rule', 0)} ({p(c['share_rule'])}), by span selection {c['by_method'].get('span_selection', 0)} ({p(c['share_span_selection'])}), failed {c['by_method'].get('failed', 0)} ({p(c['share_failed'])}).",
         f"Mean kept fraction of the judgment {p(c['mean_kept_fraction'])}; inputs with issues framed {p(c['share_with_issues'])}, evidence {p(c['share_with_evidence'])}, plaint {p(c['share_with_plaint'])}, written statement {p(c['share_with_written_statement'])}; "
         f"{c['outcome_regex_trimmed']} trimmed by the outcome-language safety pass.", "", "| ending tag | rule | span selection | failed |", "|---|---|---|---|"]
    for k, v in sorted(c["by_ending"].items()):
        L.append(f"| {k} | {v.get('rule', 0)} | {v.get('span_selection', 0)} | {v.get('failed', 0)} |")
    L += ["", "| marker | cases |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(c["by_marker"].items(), key=lambda kv: -kv[1])]
    L += ["", "Failure reasons: " + json.dumps(c["failure_reasons"]), "", "Cases that failed have NO extractive input and are excluded from every extractive-input comparison; the count is reported, never hidden."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ leak-audit sheet (human review)
def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    from scripts.judge_reliability import clopper_pearson as cp
    return cp(k, n, alpha)


def audit_sample(recs: list[dict], n: int = 100, seed: int = SEED) -> list[dict]:
    ok = [r for r in recs if r["text"]]
    strata: dict = collections.defaultdict(list)
    for r in ok:
        strata[str(r["ending"])].append(r)
    from scripts.judge_reliability import allocate
    alloc = allocate({k: len(v) for k, v in strata.items()}, n, floor=5)
    rng, out = random.Random(seed), []
    for k in sorted(strata):
        ids = sorted(strata[k], key=lambda r: r["case_id"])
        rng.shuffle(ids)
        out += ids[: alloc[k]]
    rng.shuffle(out)                                  # the sheet order must not reveal the stratum
    return out


def write_sheet(sample: list[dict], sheet: Path, key: Path) -> None:
    sheet.parent.mkdir(parents=True, exist_ok=True)
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "input_text", "last_1500_characters", "reveals_outcome (yes/no)", "where (quote or position)", "note"])
        for r in sample:
            w.writerow([r["case_id"], r["text"], r["text"][-1500:], "", "", ""])
    key.write_text(json.dumps({r["case_id"]: {"ending": r["ending"], "method": r["method"], "marker": r["marker"]} for r in sample}, indent=1), encoding="utf-8")


def score_sheet(sheet: Path, key: Path) -> dict:
    keyd = json.loads(key.read_text(encoding="utf-8"))
    rows = list(csv.DictReader(sheet.open(encoding="utf-8-sig", newline="")))
    yn = lambda v: True if (v or "").strip().lower() in ("y", "yes") else (False if (v or "").strip().lower() in ("n", "no") else None)  # noqa: E731
    lab = {r["case_id"]: yn(r.get("reveals_outcome (yes/no)")) for r in rows}
    done = {k: v for k, v in lab.items() if v is not None}
    k_all = sum(done.values())
    out = {"labelled": len(done), "of": len(rows), "reveals": k_all, "rate": k_all / len(done) if done else None, "ci95": clopper_pearson(k_all, len(done)) if done else None, "by_ending": {}}
    for e in sorted({keyd[c]["ending"] for c in done if c in keyd}, key=str):
        ids = [c for c in done if keyd.get(c, {}).get("ending") == e]
        k = sum(done[c] for c in ids)
        out["by_ending"][str(e)] = {"n": len(ids), "reveals": k, "ci95": clopper_pearson(k, len(ids))}
    out["rule"] = ("pre-registered (12 Nov 2026): the extractive input can be PRIMARY only if fewer than 5% of the audited inputs are leaky (observed share; the exact interval is reported beside it) AND at least 85% of dev winner-task cases are cut by rule "
                   "or verified span selection; otherwise it is NOT called leak-free for registration, descriptions stay primary and extractive is a robustness condition")
    out["leaky_share_below_5_percent"] = (out["rate"] < 0.05) if out["rate"] is not None else None
    return out


# ------------------------------------------------------------------ positive control
def positive_control(raw: str, rec: dict, mode: str = "tail_order", tail_chars: int = 1500) -> str | None:
    """The extractive input plus deliberately included post-decision text. tail_order: the last `tail_chars` of the raw judgment (the operative order); findings_and_order: everything after the cut."""
    if not rec.get("text") or not raw:
        return None
    if mode == "tail_order":
        return rec["text"] + "\n\n[POST-DECISION TEXT INCLUDED ON PURPOSE]\n" + raw[-tail_chars:]
    if mode == "findings_and_order":
        cut = rule_cut(raw) or {"pos": len(rec["text"])}
        return rec["text"] + "\n\n[POST-DECISION TEXT INCLUDED ON PURPOSE]\n" + raw[cut["pos"]:]
    raise ValueError(mode)


# ------------------------------------------------------------------ cli
def _llm_fn(model: str | None):
    def fn(prompt: str):
        from app import llm
        from scripts import eval_models
        return llm.generate_json(prompt, system=llm.SYSTEM_PROMPT, max_tokens=2000, temperature=0.0, model=model or eval_models.pipeline_model())
    return fn


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--predictions", required=True)
    b.add_argument("--cases", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--markers-extra")
    b.add_argument("--allow-llm", action="store_true", help="enable span selection for cases with no rule marker (paid API)")
    b.add_argument("--yes", action="store_true", help="required with --allow-llm")
    b.add_argument("--llm-model")
    b.add_argument("--cut-rule", choices=["v1", "v2"], default="v1", help="v2 = discussion-start cut (14 Nov 2026); v1 kept for reproducibility of the first build")
    b.add_argument("--reuse-span", help="v2 only: the v1 extractive_inputs.jsonl whose verified span selections may be reused (no new call)")
    s = sub.add_parser("audit-sheet")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--sheet", default="annotation/extractive_leak_audit.csv")
    sc = sub.add_parser("audit-score")
    sc.add_argument("--sheet", required=True)
    sc.add_argument("--key", required=True)
    pc = sub.add_parser("positive-control")
    pc.add_argument("--predictions", required=True)
    pc.add_argument("--cases", required=True)
    pc.add_argument("--out", required=True)
    pc.add_argument("--mode", choices=["tail_order", "findings_and_order"], default="tail_order")
    a = ap.parse_args(argv)

    if a.cmd == "audit-score":
        print(json.dumps(score_sheet(Path(a.sheet), Path(a.key)), indent=1))
        return 0
    out = Path(a.out)
    if a.cmd == "audit-sheet":
        recs = [json.loads(ln) for ln in (out / "extractive_inputs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        sample = audit_sample(recs, a.n)
        write_sheet(sample, Path(a.sheet), out / "leak_audit_key.json")
        print(f"{len(sample)} inputs -> {a.sheet} (ending tags are in {out / 'leak_audit_key.json'}, not on the sheet)")
        return 0

    from scripts.procedural_cue_probe import load_raw
    doc = json.loads(Path(a.predictions).read_text(encoding="utf-8"))
    recs_in = json.loads(Path(a.cases).read_text(encoding="utf-8"))
    raw_cases = {r["case_id"]: r for r in (recs_in.values() if isinstance(recs_in, dict) else recs_in) if isinstance(r, dict) and r.get("case_id")}
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "positive-control":
        lines = []
        for c in doc["cases"]:
            raw = load_raw(raw_cases[c["case_id"]]) if c["case_id"] in raw_cases else None
            rec = build_one(c["case_id"], raw, c.get("ending"))
            text = positive_control(raw or "", rec, a.mode)
            if text:
                lines.append({"case_id": c["case_id"], "ending": c.get("ending"), "condition": f"positive_control_{a.mode}", "text": text})
        (out / f"positive_control_{a.mode}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n", encoding="utf-8")
        print(f"{len(lines)} positive-control inputs -> {out / f'positive_control_{a.mode}.jsonl'}")
        return 0
    if a.cut_rule == "v2":
        if a.allow_llm:
            print("v2 makes no API call: span selection is only reused from --reuse-span")
            return 2
        prior = {}
        if a.reuse_span:
            prior = {r["case_id"]: r for r in (json.loads(ln) for ln in Path(a.reuse_span).read_text(encoding="utf-8").splitlines() if ln.strip())}
        recs = []
        for c in doc["cases"]:
            raw = load_raw(raw_cases[c["case_id"]]) if c["case_id"] in raw_cases else None
            recs.append(build_one_v2(c["case_id"], raw, c.get("ending"), prior.get(c["case_id"])))
        (out / "extractive_inputs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
        cov = coverage(recs)
        (out / "coverage_report.json").write_text(json.dumps(cov, indent=1), encoding="utf-8")
        (out / "COVERAGE.md").write_text(coverage_md(cov), encoding="utf-8")
        print(json.dumps({k: cov.get(k) for k in ("n", "by_method", "share_rule", "share_failed")}))
        return 0
    llm_fn = None
    if a.allow_llm:
        if not a.yes:
            print("--allow-llm makes paid API calls (one per case without a rule marker); add --yes to proceed")
            return 3
        llm_fn = _llm_fn(a.llm_model)
    recs = []
    for c in doc["cases"]:
        raw = load_raw(raw_cases[c["case_id"]]) if c["case_id"] in raw_cases else None
        recs.append(build_one(c["case_id"], raw, c.get("ending"), llm_fn, a.markers_extra))
    (out / "extractive_inputs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    cov = coverage(recs)
    (out / "coverage_report.json").write_text(json.dumps(cov, indent=1), encoding="utf-8")
    (out / "COVERAGE.md").write_text(coverage_md(cov), encoding="utf-8")
    print(json.dumps({k: cov[k] for k in ("n", "by_method", "share_rule", "share_failed", "outcome_regex_trimmed")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
