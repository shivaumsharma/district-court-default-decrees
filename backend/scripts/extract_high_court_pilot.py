"""LLM extraction for the High Court pilot cases (second data source): turn each fetched judgment into an evaluation-case record.

Reuses the district corpus's own combined extract-and-classify step (scripts/source_free_judgments.extract_and_classify) so both sources produce the same fields
(category, 120-200 word case_description, 80-150 word expected_outcome). Differences, all deliberate:
  * Name redaction has a second net: party names are taken from the metadata title ("CS/881/2018 of A Vs B") and stripped from the generated text. The district source
    has no such net.
  * The REAL WINNER comes from the court's own disposal field (decreed -> claimant, dismissed on the merits -> respondent), stored as `claimant_prevailed_real_label` so
    the scorer uses it instead of asking an LLM to read LLM-written text. `--validate-winner` then asks the LLM what the recorded outcome says and reports agreement with
    the field, which is a direct check of the metadata mapping.
  * The same gate as the district source applies (genuine civil dispute, final merits decision, known category). Rejections are counted by reason.
Resumable: every attempted CNR is recorded in the output tally, so a rerun never pays for the same case twice.

Run (from backend/, needs the Sarvam key; DIGINYAYA_USE_LLM must not be 0):
  python -m scripts.high_court_pilot --n 150            # fetch the PDFs first
  python -m scripts.extract_high_court_pilot --validate-winner
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import sys
import threading
from pathlib import Path

sys.path.insert(0, ".")

PILOT_DIR = Path(__file__).resolve().parent.parent / "data_cache" / "hc_pilot"
OUT = PILOT_DIR / "extracted.json"
TALLY = PILOT_DIR / "extracted.tally.json"
MIN_TEXT = 1500
_FOOTER = re.compile(r"https?://www\.mhc\.tn\.gov\.in/judis\S*|Page\s+No\.?\s*\d+\s+of\s+\d+|^\s*\d+\s*/\s*\d+\s*$|Certified to be true copy.*", re.I | re.M)
_TITLE = re.compile(r"^\s*\S+\s+of\s+(.+?)\s+vs\.?\s+(.+?)\s*$", re.I)
_TRAIL = re.compile(r"\s+(?:and|&)\s+(?:\d+\s+)?(?:ors|others|anr|another)\.?\s*$", re.I)


def clean_text(raw: str) -> str:
    """Light cleanup of pdftotext output: drop page footers and certification text, collapse blank space."""
    t = _FOOTER.sub(" ", raw or "")
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n\n", t).strip()


def party_names(title: str) -> list[str]:
    """['NOVEX COMMUNICATIONS PVT.LTD', 'HOTEL SUNWAY MANOR'] from 'CS/881/2018 of NOVEX COMMUNICATIONS PVT.LTD Vs HOTEL SUNWAY MANOR'."""
    m = _TITLE.match(title or "")
    if not m:
        return []
    return [n for n in (_TRAIL.sub("", g).strip() for g in m.groups()) if len(n) > 2]


def redact(text: str, names: list[str]) -> str:
    for n in sorted(names, key=len, reverse=True):
        text = re.sub(re.escape(n), "[REDACTED PARTY NAME]", text, flags=re.I)
    return text


def label_from_klass(klass: str) -> bool | None:
    return {"claimant": True, "respondent": False}.get(klass)


# Intellectual-property suits are outside the product's scope (capability level L1 at most) but are common on the High Court original side, and the
# extractor files them under "contract_disputes". Excluded by wording in the generated text, and counted.
_IP = re.compile(r"copyright|trade ?mark|passing[- ]off|\bpatent|industrial design|design infring|geographical indication|infring\w+ of (?:the )?(?:plaintiff'?s? )?(?:mark|brand)", re.I)


def build_case(meta: dict, fields: dict) -> tuple[dict | None, str]:
    from scripts.source_free_judgments import OUR_CATEGORIES

    cat = fields.get("category")
    desc = str(fields.get("case_description") or "").strip()
    outcome = str(fields.get("expected_outcome") or "").strip()
    if not fields.get("is_genuine_civil_dispute"):
        return None, "not a genuine civil dispute"
    if not fields.get("is_final_merits_decision"):
        return None, "not a final merits decision"
    if cat not in OUR_CATEGORIES:
        return None, "category not mapped"
    if not desc or not outcome:
        return None, "empty description or outcome"
    if _IP.search(desc) or _IP.search(outcome):
        return None, "intellectual property (out of scope)"
    names = party_names(meta["title"])
    cited = fields.get("cited_precedent")
    return {
        "case_id": f"HC-EVAL-{meta['cnr']}", "category": cat, "language": "en",
        "case_description": redact(desc, names), "expected_outcome": redact(outcome, names),
        "cited_precedent": (str(cited).strip() if cited and str(cited).lower() != "null" else None),
        "escalation_expected": False, "condition_type": None,
        "claimant_prevailed_real_label": label_from_klass(meta["klass"]),
        "source": {"docid": meta["cnr"], "title": meta["title"].split(" of ")[0], "court": "Madras High Court (original side)",
                   "year": int(meta["year"]), "url": None, "disposal_field": meta["disposal_nature"], "real_winner_source": "metadata_disposal",
                   "bench": meta.get("bench")},
        "verified": False,
    }, ""


def hc_window(text: str, head: int = 3400, tail: int = 5000) -> str:
    """What the extractor sees. The shared extractor keeps the first 6,000 and last 2,500 characters of anything longer than 8,500, which cuts the operative decree
    out of long High Court judgments (their directions run on for pages before the signature). This keeps the opening (parties, facts) and a longer end (findings,
    decree, costs), and is itself short enough (8,405 characters) that the shared window passes it through untouched."""
    if len(text) <= head + tail + 100:
        return text
    return text[:head] + "\n...\n" + text[-tail:]


RETRYABLE = "llm extraction failed"


def extract_one(meta: dict, text: str, extractor, attempts: int = 3, backoff: float = 35.0) -> tuple[dict | None, str]:
    """A failed LLM call is NOT a rejection: the provider can fail or the circuit breaker can open under load (it did, on a 924-case run: 726 calls
    failed together). It is retried after a pause longer than the breaker's cool-down, and if it still fails it is recorded as retryable, never as a verdict on the case."""
    import time

    window = hc_window(text)
    for attempt in range(attempts):
        fields = extractor(window, "civil suit")
        if fields:
            return build_case(meta, fields)
        if attempt < attempts - 1:
            time.sleep(backoff)
    return None, RETRYABLE


def validate_winner(cases: list[dict], llm_winner) -> dict:
    """Agreement between the court's disposal field and an LLM reading of the recorded outcome (the field is NOT shown to the LLM)."""
    agree = both = 0
    disagree = []
    for c in cases:
        got = llm_winner(c)
        if got is None:
            continue
        both += 1
        if got == c["claimant_prevailed_real_label"]:
            agree += 1
        else:
            disagree.append({"case_id": c["case_id"], "field": c["source"]["disposal_field"], "llm_says_claimant_won": got,
                             "outcome": c["expected_outcome"][:160]})
    return {"compared": both, "agree": agree, "agreement": (agree / both) if both else None, "disagreements": disagree}


def main() -> int:
    global PILOT_DIR, OUT, TALLY
    from scripts import judge_real_outcomes as j
    from scripts.source_free_judgments import extract_and_classify

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--validate-winner", action="store_true")
    ap.add_argument("--dir", default=str(PILOT_DIR), help="directory written by high_court_pilot (pilot.json + texts/)")
    args = ap.parse_args()
    PILOT_DIR = Path(args.dir)
    OUT, TALLY = PILOT_DIR / "extracted.json", PILOT_DIR / "extracted.tally.json"

    pilot = json.loads((PILOT_DIR / "pilot.json").read_text(encoding="utf-8"))["cases"]
    tally = {"attempted": {}, "added": []}
    if TALLY.exists():
        tally = json.loads(TALLY.read_text(encoding="utf-8"))
    kept = {c["case_id"]: c for c in (json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else [])}
    todo = [m for m in pilot if tally["attempted"].get(m["cnr"]) in (None, RETRYABLE) and m.get("found") and label_from_klass(m["klass"]) is not None]
    print(f"{len(todo)} to extract ({sum(1 for v in tally['attempted'].values() if v == RETRYABLE)} earlier failures re-queued)")
    if args.limit:
        todo = todo[: args.limit]
    lock = threading.Lock()

    def work(meta: dict) -> None:
        f = PILOT_DIR / "texts" / f"{meta['cnr']}.txt"
        text = clean_text(f.read_text(encoding="utf-8")) if f.exists() else ""
        if len(text) < MIN_TEXT:
            case, why = None, "no usable text layer"
        else:
            case, why = extract_one(meta, text, extract_and_classify)
        with lock:
            tally["attempted"][meta["cnr"]] = "added" if case else why
            if case:
                kept[case["case_id"]] = case
            OUT.write_text(json.dumps(list(kept.values()), ensure_ascii=False, indent=1), encoding="utf-8")
            TALLY.write_text(json.dumps(tally), encoding="utf-8")
            print(f"  {meta['cnr']}: {'added (' + case['category'] + ')' if case else why}", flush=True)

    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, todo))

    reasons: dict[str, int] = {}
    for v in tally["attempted"].values():
        reasons[v] = reasons.get(v, 0) + 1
    n = len(tally["attempted"])
    print(f"\nattempted {n}; added {reasons.get('added', 0)} ({100 * reasons.get('added', 0) / max(n, 1):.1f}% yield)")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        if k != "added":
            print(f"  rejected: {k}: {v}")
    cases = list(kept.values())
    by = {}
    for c in cases:
        by.setdefault((c["category"], c["claimant_prevailed_real_label"]), 0)
        by[(c["category"], c["claimant_prevailed_real_label"])] += 1
    print("kept by (category, claimant won):", {f"{k[0]}/{'C' if k[1] else 'R'}": v for k, v in sorted(by.items())})
    if args.validate_winner and cases:
        res = validate_winner(cases, lambda c: j.real_winner({**c, "claimant_prevailed_real_label": None})["value"])
        (PILOT_DIR / "winner_validation.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\ndisposal field vs LLM reading of the outcome: agree {res['agree']}/{res['compared']}"
              f" ({100 * res['agreement']:.1f}%)" if res["compared"] else "\nnothing to compare")
        for d in res["disagreements"][:6]:
            print("  DISAGREE", d["case_id"], "| field:", d["field"], "| llm says claimant won:", d["llm_says_claimant_won"], "|", d["outcome"][:100])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
