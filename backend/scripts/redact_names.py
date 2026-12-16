"""NER-based name removal, with its recall MEASURED rather than assumed.

Uses spaCy `en_core_web_lg` (model name and version are returned by `model_info()` and must be recorded wherever the tool is used). PERSON and ORG spans are replaced; known party
names (for example from a case title) are also replaced by exact, case-insensitive match. GPE, dates and amounts are kept.

LIMITS, stated up front: a general English NER model is not trained on Indian legal text. `en_core_web_sm` missed an Indian personal name and a judge in a test sentence; `en_core_web_lg`
found them, but its recall on real judgment headers is measured by `evaluate_recall` below and must be reported with any release. NER reduces identifiers; it does not guarantee
their absence. Nothing in the release manifest relies on it, because the manifest carries no free text at all.

CLI (from backend/):  python -m scripts.redact_names --recall data_cache/hc_scale   # measure recall on High Court judgment headers against the party names in the case titles
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")

MODEL = "en_core_web_lg"
LABELS = {"PERSON", "ORG"}
PLACEHOLDER = "[NAME]"
_nlp = None


def _load():
    global _nlp
    if _nlp is None:
        import spacy

        _nlp = spacy.load(MODEL)
    return _nlp


def model_info() -> dict:
    nlp = _load()
    import spacy

    return {"library": "spacy", "library_version": spacy.__version__, "model": MODEL, "model_version": nlp.meta.get("version"), "labels_redacted": sorted(LABELS)}


def normalise_caps(text: str) -> str:
    """Title-case words written in ALL CAPS (court headers shout party names: 'DIXCY TEXTILES PVT LTD'), which general NER models miss. Same length, so character offsets
    still map back onto the original text."""
    return re.sub(r"\b[A-Z][A-Z.'&-]{1,}\b", lambda m: m.group(0).title(), text)


_HONORIFIC = re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Dr|Smt|Shri|Sri|Thiru|Tmt|Kum|M/s)\.?\s*[A-Z][\w.'-]*(?:[ \t]+[A-Z][\w.'-]*){0,3}")
_LEAD_HONORIFIC = re.compile(r"^(?:Mr|Mrs|Ms|Miss|Dr|Smt|Shri|Sri|Thiru|Tmt|Kum|M/s)\.?\s*", re.I)


_VS = re.compile(r"^\s*(?:vs?\.?|versus|\.\.vs\.\.)\s*$", re.I)
_ROLE = re.compile(r"\b(?:plaintiffs?|defendants?|petitioners?|respondents?|appellants?|applicants?|claimants?|opposite part(?:y|ies))\b", re.I)
_CASE_NO = re.compile(r"\b(?:No|Nos)\.?\s*\d|\bof\s+(?:19|20)\d\d\b|IN THE HIGH COURT|DISTRICT COURT|^\s*CORAM|JUSTICE|^\s*DATED", re.I)


def party_block_spans(text: str) -> list[tuple[int, int, str]]:
    """Names in the pleading block of a judgment header: 'Name ..Plaintiff' lines before 'Vs.', and the name lines (numbered or the first unnumbered one) after it, up to the line
    carrying the role word. Address lines (containing digits) and case-number lines are skipped. Court-format specific; complements the NER model, which misses these."""
    lines, pos = [], 0
    for ln in text.splitlines(keepends=True):
        lines.append((pos, ln))
        pos += len(ln)
    out: list[tuple[int, int, str]] = []

    def take(start: int, raw: str, strip_role: bool) -> None:
        body = raw.rstrip("\n")
        m = re.match(r"^(\s*)(?:\d+\.\s*)?", body)
        a = m.end()
        seg = body[a:]
        if strip_role:
            seg = re.split(r"\s*\.{2,}|\s+(?=" + _ROLE.pattern + ")", seg, maxsplit=1, flags=re.I)[0]
        seg = re.split(r",", seg, maxsplit=1)[0].rstrip(" .,;")
        if len(seg.strip()) >= 3 and not re.search(r"\d", seg):
            out.append((start + a, start + a + len(seg), "party-block"))

    vs_idx = [i for i, (_, ln) in enumerate(lines) if _VS.match(ln.strip())]
    for vi in vs_idx[:1]:
        j = vi - 1
        while j >= 0 and not lines[j][1].strip():
            j -= 1
        k = j
        while k >= 0 and lines[k][1].strip() and not _CASE_NO.search(lines[k][1]) and vi - k <= 6:
            take(lines[k][0], lines[k][1], True)
            k -= 1
        first_unnumbered_done = False
        for i in range(vi + 1, min(len(lines), vi + 25)):
            ln = lines[i][1]
            if not ln.strip():
                continue
            numbered = bool(re.match(r"^\s*\d+\.\s*\S", ln))
            if numbered or not first_unnumbered_done:      # numbered entries are names; an unnumbered line is a name only if it is the first line after "Vs."
                take(lines[i][0], ln, True)
            first_unnumbered_done = True
            if _ROLE.search(ln):
                break
    return out


def spans(text: str, known: list[str] | None = None, rules: bool = True) -> list[tuple[int, int, str]]:
    """(start, end, kind) for every span to remove: NER PERSON/ORG, honorific-prefixed names (rule layer, `rules=False` turns it off), and exact matches of known names. Overlaps merged."""
    found: list[tuple[int, int, str]] = []
    if text.strip():
        norm = normalise_caps(text)
        for e in _load()(norm).ents:
            if e.label_ in LABELS:
                found.append((e.start_char, e.end_char, "ner"))
        if rules:
            for m in _HONORIFIC.finditer(norm):
                found.append((m.start(), m.end(), "rule"))
            found.extend(party_block_spans(text))
    for name in sorted(known or [], key=len, reverse=True):
        if len(name) > 2:
            for m in re.finditer(re.escape(name), text, flags=re.I):
                found.append((m.start(), m.end(), "known"))
    found.sort()
    merged: list[tuple[int, int, str]] = []
    for s, e, k in found:
        if merged and s <= merged[-1][1]:
            ps, pe, pk = merged[-1]
            merged[-1] = (ps, max(pe, e), pk if pk == "known" else k)
        else:
            merged.append((s, e, k))
    return merged


def redact(text: str, known: list[str] | None = None) -> str:
    out, last = [], 0
    for s, e, _ in spans(text, known):
        out.append(text[last:s])
        out.append(PLACEHOLDER)
        last = e
    out.append(text[last:])
    return "".join(out)


def covered(name: str, text: str, found: list[tuple[int, int, str]], min_fraction: float = 0.8) -> bool:
    """Is EVERY occurrence of `name` in `text` removed? An occurrence counts if the spans (any kind except `known`) cover at least `min_fraction` of the name's characters once a
    leading honorific (Mr., Mrs., M/s ...) is ignored: the honorific is a title, not an identifier. A name that never occurs counts as covered."""
    core = _LEAD_HONORIFIC.sub("", name).strip()
    if len(core) < 3:
        return True
    ok = True
    for m in re.finditer(re.escape(core), text, flags=re.I):
        a, b = m.start(), m.end()
        cov = sum(max(0, min(b, e) - max(a, s)) for s, e, k in found if k != "known")
        ok = ok and cov >= min_fraction * (b - a)
    return ok


def evaluate_recall(items: list[dict], header_chars: int = 2500) -> dict:
    """items: [{'text', 'names': [party names]}]. Recall = share of known party names whose occurrences in the header were caught by the NER model ALONE (known-name matching is
    switched off, so this measures the model, not the lookup)."""
    total = hit_model = hit_rules = 0
    missed = []
    for it in items:
        head = it["text"][:header_chars]
        f_model, f_rules = spans(head, None, rules=False), spans(head, None, rules=True)
        for n in it["names"]:
            core = _LEAD_HONORIFIC.sub("", n).strip()
            if len(core) >= 3 and re.search(re.escape(core), head, flags=re.I):
                total += 1
                hit_model += covered(n, head, f_model)
                if covered(n, head, f_rules):
                    hit_rules += 1
                else:
                    missed.append(n)
    return {"names_present_in_headers": total, "caught_by_ner_alone": hit_model, "recall_ner_alone": (hit_model / total) if total else None,
            "caught_by_ner_plus_honorific_rules": hit_rules, "recall_ner_plus_rules": (hit_rules / total) if total else None, "missed_examples": missed[:8], **model_info()}


def main() -> int:
    from scripts.extract_high_court_pilot import clean_text, party_names

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recall", required=True, help="directory with pilot.json and texts/ (e.g. data_cache/hc_scale)")
    ap.add_argument("--limit", type=int, default=150)
    a = ap.parse_args()
    d = Path(a.recall)
    meta = json.loads((d / "pilot.json").read_text(encoding="utf-8"))["cases"]
    items = []
    for c in meta:
        f = d / "texts" / f"{c['cnr']}.txt"
        if f.exists():
            items.append({"text": clean_text(f.read_text(encoding="utf-8")), "names": party_names(c["title"])})
        if len(items) >= a.limit:
            break
    print(json.dumps(evaluate_recall(items), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
