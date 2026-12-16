"""M0 feasibility scan of the 'more information' workstream (24 Nov 2026). DEV ONLY, CPU only, no model call, no test case, no answer key. COUNTS ONLY: no case text, no name and no
amount is printed or stored (party type is a category; patterns are tested, not extracted). Defined after development results were seen.

Population: dev winner-task cases (v1 ending tag ex_parte_decreed, decreed or dismissed) with raw judgment text. Features are tested on the FULL raw text (to see what exists), and
the pre-discussion features (relief type, amount, interest rate) also on the v3 cut input where there is one. Split by state and by ending tag.
Also: where the evidence-appendix heading sits relative to the operative order, and how long the block from the heading to the end of the text is.

Run (from backend/):  python -m scripts.paper1_m0_scan
Output: data_cache/paper1/review_fixes/m0_scan.json and M0_SCAN.md
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")
DATA = Path(__file__).resolve().parent.parent / "data_cache"
OUT = DATA / "paper1" / "review_fixes"
RXI = re.I
APPENDIX = re.compile(r"appendix\s+of\s+evidence|witnesses\s+examined|documents\s+marked|list\s+of\s+(?:witnesses|exhibits)|\bexhibits\b\s*(?::|marked)|evidence\s+appendix", RXI)
APPX_STRICT = re.compile(r"appendix\s+of\s+evidence|witnesses\s+examined|documents\s+marked", RXI)
PW = re.compile(r"\bP\.?\s?W\.?\s?-?\s?\d+\b", RXI)
DW = re.compile(r"\bD\.?\s?W\.?\s?-?\s?\d+\b", RXI)
DEF_NIL = re.compile(r"(?:defendants?|respondents?)\b[^.\n]{0,60}?(?:witness(?:es)?|evidence)?\s*[:\-–]?\s*\b(?:nil|none)\b|\bno\s+(?:oral\s+)?(?:witnesses?|evidence)\s+(?:was\s+|were\s+)?(?:adduced|examined|let\s+in|produced)\s+(?:on\s+behalf\s+of|by)\s+(?:the\s+)?(?:defendants?|respondents?)|\bnil\b", RXI)
EX_A = re.compile(r"\bEx(?:hibit)?s?\.?\s*A[\s\-]?\d+", RXI)
EX_P = re.compile(r"\bEx(?:hibit)?s?\.?\s*P[\s\-]?\d+", RXI)
EX_B = re.compile(r"\bEx(?:hibit)?s?\.?\s*B[\s\-]?\d+", RXI)
EX_D = re.compile(r"\bEx(?:hibit)?s?\.?\s*D[\s\-]?\d+", RXI)
WS_ANY = re.compile(r"written\s+statement", RXI)
WS_FILED = re.compile(r"(?:filed|filing|submitted|presented)\s+(?:a\s+|his\s+|her\s+|their\s+|the\s+)?(?:detailed\s+|separate\s+|common\s+)?written\s+statement|written\s+statement\s+(?:was|were|has\s+been|had\s+been)\s+(?:filed|submitted)", RXI)
WS_NOT = re.compile(r"(?:not|no|failed\s+to|did\s+not|fail(?:ed)?\s+to)\s+(?:file|filed|filing)\s+(?:any\s+|a\s+|the\s+)?written\s+statement|no\s+written\s+statement|written\s+statement\s+(?:was|were)\s+not\s+filed|time\s+(?:for|to\s+file)\s+(?:filing\s+)?(?:the\s+)?written\s+statement", RXI)
PARTY = {
    "bank": re.compile(r"\bbank\b", RXI),
    "finance company": re.compile(r"\bfinance\b|\bfinancial\b|\bnbfc\b|\bleasing\b|\bchit\s*fund", RXI),
    "co-operative society": re.compile(r"co[\s\-]?operative|\bcredit\s+society\b|\bmutually\s+aided\b", RXI),
    "government body": re.compile(r"\bgovernment\b|\bstate\s+of\b|\bunion\s+of\s+india\b|\bmunicipal\w*|\bcorporation\b|\bpanchayat\w*|\bcollector\b|\bmandal\b|\brevenue\s+department\b|\bdepartment\b|\bboard\b", RXI),
}
RELIEF = {
    "recovery of money": re.compile(r"recovery\s+of\s+(?:money|rs|a\s+sum|the\s+amount|amount|debt)|money\s+suit|recover\s+(?:the\s+)?(?:sum|amount|money)|promissory\s+note", RXI),
    "partition": re.compile(r"\bpartition\b", RXI),
    "declaration / title": re.compile(r"\bdeclaration\b|\btitle\b", RXI),
    "injunction": re.compile(r"\binjunction\b", RXI),
    "possession / eviction": re.compile(r"\bpossession\b|\beviction\b|\bevict\b", RXI),
    "specific performance": re.compile(r"specific\s+performance", RXI),
}
AMOUNT = re.compile(r"\b(?:rs\.?|rupees|inr)\s*[\d,]{3,}", RXI)
INTEREST = re.compile(r"\binterest\b[^.]{0,80}?(?:\d+(?:\.\d+)?\s*(?:%|per\s*cent|percent|p\.?a\.?|per\s+annum))|(?:\d+(?:\.\d+)?\s*(?:%|per\s*cent|percent|p\.?a\.?|per\s+annum))[^.]{0,40}?\binterest\b", RXI)
TERMINATORS = re.compile(r"\bin\s+the\s+result\b|\bdecree\b|\bdated\s+this\b|\bpronounced\b|\bsenior\s+civil\s+judge\b|\bdistrict\s+judge\b|\bsigned\b|\btyped\b", RXI)


def main() -> int:
    import scripts.paper1_district_dev as dd
    from scripts.procedural_cue_probe import is_operative, load_raw, sentences

    cases = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    man = json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))
    assert not ({c["case_id"] for c in cases} & set(man["test_ids"]))
    v3 = {}
    for x in (DATA / "paper1" / "extractive_v3" / "extractive_inputs.jsonl").read_text(encoding="utf-8").splitlines():
        if x.strip():
            r = json.loads(x)
            if r.get("text"):
                v3[r["case_id"]] = r["text"]
    rows = []
    pos_stats = collections.Counter()
    block_len = []
    for c in cases:
        tag = (c.get("source") or {}).get("disposal")
        if tag not in ("ex_parte_decreed", "decreed", "dismissed"):
            continue
        raw = load_raw(c)
        if not raw or len(raw) < 300:
            continue
        state = ((c.get("source") or {}).get("court") or "").rsplit(",", 1)[-1].strip() or "?"
        head = raw[:1500]
        f = {"appendix_heading_any": bool(APPENDIX.search(raw)), "appendix_heading_strict": bool(APPX_STRICT.search(raw)), "PW": bool(PW.search(raw)), "DW": bool(DW.search(raw)),
             "defendant_NIL_or_no_defence_evidence": bool(DEF_NIL.search(raw)), "Ex_A_or_P_plaintiff_series": bool(EX_A.search(raw) or EX_P.search(raw)), "Ex_B_or_D_defendant_series": bool(EX_B.search(raw) or EX_D.search(raw)),
             "written_statement_mentioned": bool(WS_ANY.search(raw)), "written_statement_filed": bool(WS_FILED.search(raw)), "written_statement_not_filed": bool(WS_NOT.search(raw))}
        ptypes = [k for k, rx in PARTY.items() if rx.search(head)]
        f["party_type_institutional_in_title"] = bool(ptypes)
        for k in PARTY:
            f["party_" + k] = k in ptypes
        t = v3.get(c["case_id"])
        f["has_v3_input"] = t is not None
        for k, rx in RELIEF.items():
            f["relief: " + k] = bool(rx.search(t)) if t else None
        f["amount_in_pre_discussion_text"] = bool(AMOUNT.search(t)) if t else None
        f["interest_rate_in_pre_discussion_text"] = bool(INTEREST.search(t)) if t else None
        if f["appendix_heading_strict"]:
            m = APPX_STRICT.search(raw)
            h = m.start()
            ops = [a for a, _b, s in sentences(raw) if is_operative(s)]
            if not ops:
                pos_stats["no operative sentence found"] += 1
            else:
                first_op, last_op = min(ops), max(ops)
                if h > last_op:
                    pos_stats["heading AFTER the last operative sentence"] += 1
                elif h < first_op:
                    pos_stats["heading BEFORE the first operative sentence"] += 1
                else:
                    pos_stats["heading BETWEEN operative sentences (inside)"] += 1
            tail = raw[h:]
            block_len.append(len(tail))
            mt = TERMINATORS.search(tail, 40)
            pos_stats["a terminator word follows the heading" if mt else "no terminator after the heading (block runs to the end of the text)"] += 1
            pos_stats["heading in the last 25% of the text" if h / len(raw) >= 0.75 else "heading earlier than the last 25%"] += 1
        rows.append({"state": state, "tag": tag, **f})
    n = len(rows)
    keys = [k for k in rows[0] if k not in ("state", "tag", "has_v3_input") and not k.startswith("relief:") and k not in ("amount_in_pre_discussion_text", "interest_rate_in_pre_discussion_text")]
    pre_keys = [k for k in rows[0] if k.startswith("relief:") or k in ("amount_in_pre_discussion_text", "interest_rate_in_pre_discussion_text")]

    def pct(rs, k):
        vals = [r[k] for r in rs if r[k] is not None]
        return None if not vals else 100 * sum(vals) / len(vals), len(vals)

    res = {"n_winner_task_with_text": n, "n_with_v3_input": sum(r["has_v3_input"] for r in rows), "by": {}, "appendix_position": dict(pos_stats), "block_length_chars": {}}
    groups = {"all": rows}
    for s in sorted({r["state"] for r in rows}, key=lambda s: -sum(r["state"] == s for r in rows))[:3]:
        groups[f"state: {s}"] = [r for r in rows if r["state"] == s]
    for t in ("ex_parte_decreed", "decreed", "dismissed"):
        groups[f"tag: {t}"] = [r for r in rows if r["tag"] == t]
    for g, rs in groups.items():
        res["by"][g] = {"n": len(rs), **{k: round(pct(rs, k)[0], 1) for k in keys + pre_keys if pct(rs, k)[0] is not None}}
    if block_len:
        block_len.sort()
        res["block_length_chars"] = {"n_with_strict_heading": len(block_len), "median": block_len[len(block_len) // 2], "p10": block_len[len(block_len) // 10], "p90": block_len[9 * len(block_len) // 10]}
    (OUT / "m0_scan.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    cols = list(groups)
    L = ["# M0 feasibility scan: what information exists in the judgments (DEV winner-task cases; COUNTS ONLY)", "", f"{n:,} winner-task dev cases with raw text; {res['n_with_v3_input']:,} also have a v3 pre-discussion input. Percent of cases whose text matches a fixed pattern; no text was printed or stored.", "",
         "| feature | " + " | ".join(f"{g} (n={res['by'][g]['n']:,})" for g in cols) + " |", "|---|" + "---|" * len(cols)]
    for k in keys:
        L.append(f"| {k} | " + " | ".join(f"{res['by'][g].get(k, float('nan')):.1f}%" for g in cols) + " |")
    L += ["", "Pre-discussion features (denominator: cases with a v3 input):", "", "| feature | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k in pre_keys:
        L.append(f"| {k} | " + " | ".join((f"{res['by'][g][k]:.1f}%" if k in res['by'][g] else "n/a") for g in cols) + " |")
    L += ["", "## Evidence appendix: where it sits (cases with a strict heading: appendix of evidence / witnesses examined / documents marked)", ""] + [f"* {k}: {v:,}" for k, v in sorted(pos_stats.items(), key=lambda kv: -kv[1])]
    if res["block_length_chars"]:
        b = res["block_length_chars"]
        L.append(f"* characters from the heading to the end of the text: median {b['median']:,}, 10th percentile {b['p10']:,}, 90th percentile {b['p90']:,} (n={b['n_with_strict_heading']:,})")
    (OUT / "M0_SCAN.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
