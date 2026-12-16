"""S2 and S3 of the 23 Nov 2026 follow-up. DEV ONLY, CPU only, no model call, no test case. The pattern lists below are FIXED here and logged in docs/paper/PREREGISTRATION.md before they are used.

S2  explicit-outcome flag: a description is flagged if a sentence has the court or the suit as the subject of dismissed / decreed / allowed (pattern list S2_PATTERNS, taken from the R2 examples).
    Counts by real winner for the contested dev descriptions (v1 tag), then L1 (a, b, d) recomputed with the flagged cases EXCLUDED (train and test) next to the unflagged numbers.
    The ids of every flagged dev case are stored for the bundle sensitivity row.
S3  possible mis-tagged defaults: contested dev cases (v1 tag decreed or dismissed; v2 tag decreed or dismissed) whose description mentions plaintiff absence, non-prosecution, default or
    inaction (S3_PATTERNS). Split by v1 tag x v2 tag; 10 seeded example sentences (sentence only).

Run (from backend/):  python -m scripts.paper1_s_checks
Output: data_cache/paper1/review_fixes/s_checks.json, S_CHECKS.md, explicit_outcome_flagged_ids.json
"""
from __future__ import annotations

import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")
DATA = Path(__file__).resolve().parent.parent / "data_cache"
OUT = DATA / "paper1" / "review_fixes"
SEED = 20261123
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
ADV = r"(?:(?:hereby|ultimately|accordingly|consequently|finally|therefore|thus|partly|partially|also)\s+)*"
S2_PATTERNS = [
    ("court [..] dismissed/decreed/allowed the suit", r"\b(?:court|judge)\b(?:\s+\w+){0,3}?\s+(?:dismissed|decreed|allowed)\s+(?:the\s+)?(?:suit|claim|plaint|case|petition)\b"),
    ("suit was/is/stands (partly) dismissed/decreed/allowed", r"\b(?:suit|claim|plaint|case|petition)\s+(?:was|is|stands|has\s+been)\s+" + ADV + r"(?:dismissed|decreed|allowed)\b"),
    ("dismissed/decreed the suit", r"\b(?:dismissed|decreed)\s+the\s+(?:suit|claim|plaint|case)\b"),
    ("decreed in favour of", r"\bdecreed\s+(?:the\s+suit\s+)?in\s+(?:the\s+)?favou?r\b"),
]
S3_PATTERNS = [
    ("plaintiff was absent / not present / unrepresented", r"\b(?:plaintiffs?|claimants?|petitioners?|appellants?)\b(?:\s+\w+){0,4}?\s+(?:was|were|remained|being|is|are)\s+(?:repeatedly\s+|continuously\s+|consistently\s+)?(?:absent|not\s+present|unrepresented)\b"),
    ("plaintiff failed to appear / attend / pursue / prosecute / pay / file / lead evidence", r"\b(?:plaintiffs?|claimants?)\b[^.]{0,60}?\b(?:failed|failure|fail)\s+to\s+(?:appear|attend|pursue|prosecute|take\s+steps|pay|file|lead\s+evidence|adduce)\b"),
    ("absence of the plaintiff", r"\babsence\s+of\s+(?:the\s+)?(?:plaintiffs?|claimants?)\b"),
    ("non-prosecution / want of prosecution / for default / inaction / non-payment of process / not pressing / no representation / called absent",
     r"\bnon[\s\-]?prosecution\b|\bwant\s+of\s+prosecution\b|\bfor\s+default\b|\bdismissed\s+(?:in|for)\s+default\b|\bdefault\s+of\s+(?:the\s+)?(?:plaintiffs?|claimants?)\b|\binaction\b|\bnon[\s\-]?payment\s+of\s+(?:process|court\s+fee|costs)\b|\bnot\s+pressing\b|\bno\s+representation\b|\bcalled\s+absent\b|\bnot\s+prosecut\w+\b"),
]


def compiled(pats):
    return [(n, re.compile(rx, re.I)) for n, rx in pats]


def sentences(text: str):
    return [s.strip() for s in SPLIT.split((text or "").replace("\n", " ")) if s.strip()]


def first_hit_sentence(text: str, cps):
    for s in sentences(text):
        for n, rx in cps:
            if rx.search(s):
                return n, s
    return None


def main() -> int:
    import scripts.paper1_district_dev as dd
    from scripts import input_quality as iq
    from scripts.tag_rule_v2 import classify_disposal_v2

    cases = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    man = json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))
    assert not ({c["case_id"] for c in cases} & set(man["test_ids"]))
    v1 = {c["case_id"]: (c.get("source") or {}).get("disposal") for c in cases}
    v2 = {c["case_id"]: classify_disposal_v2(iq.doc_text(c)) for c in cases}
    desc = {c["case_id"]: (c.get("case_description") or "") for c in cases}
    res = {"note": "DEV ONLY; pattern lists fixed and logged before use; no case text printed except the seeded example sentences of S3"}
    # ---------------- S2
    c2 = compiled(S2_PATTERNS)
    flagged = {}
    for cid, d in desc.items():
        h = first_hit_sentence(d, c2)
        if h:
            flagged[cid] = h
    con = [cid for cid in desc if v1[cid] in ("decreed", "dismissed") and desc[cid].strip()]
    by = {"claimant won (v1 decreed)": [c for c in con if v1[c] == "decreed"], "respondent won (v1 dismissed)": [c for c in con if v1[c] == "dismissed"]}
    s2 = {"patterns": [n for n, _ in S2_PATTERNS], "all_dev_descriptions": len(desc), "flagged_all_dev": len(flagged), "contested": {}}
    for k, ids in by.items():
        f = [c for c in ids if c in flagged]
        s2["contested"][k] = {"n": len(ids), "flagged": len(f), "rate": len(f) / len(ids), "by_pattern": dict(collections.Counter(flagged[c][0] for c in f))}
    ex = [c for c in desc if v1[c] == "ex_parte_decreed" and desc[c].strip()]
    s2["ex_parte_descriptions"] = {"n": len(ex), "flagged": sum(1 for c in ex if c in flagged), "rate": sum(1 for c in ex if c in flagged) / max(1, len(ex))}
    (OUT / "explicit_outcome_flagged_ids.json").write_text(json.dumps(sorted(flagged)), encoding="utf-8")
    # L1 with the flagged cases excluded
    from scripts import paper1_leak_checks as lk

    full = json.loads((OUT / "leak_meter.json").read_text(encoding="utf-8"))
    ex_l1 = lk.l1(exclude=set(flagged))
    s2["L1_full_vs_flagged_excluded"] = {"full": {k: full["rows"][k] for k in ("a_case_type_only", "b_case_type_plus_tfidf_description", "d_tfidf_description_only")} | {"n": full["n_contested"], "b_minus_a": full["b_minus_a"]},
                                         "flagged_excluded": {k: ex_l1["rows"][k] for k in ("a_case_type_only", "b_case_type_plus_tfidf_description", "d_tfidf_description_only")} | {"n": ex_l1["n_contested"], "b_minus_a": ex_l1["b_minus_a"], "c_minus_a": ex_l1["c_minus_a"],
                                                                                                                                                                        "c_case_type_plus_tfidf_v2_extract": ex_l1["rows"]["c_case_type_plus_tfidf_v2_extract"]}}
    res["S2"] = s2
    # ---------------- S3
    c3 = compiled(S3_PATTERNS)
    hits = {}
    for cid in con:
        h = first_hit_sentence(desc[cid], c3)
        if h:
            hits[cid] = h
    tab = collections.defaultdict(lambda: [0, 0])
    for cid in con:
        key = (v1[cid], v2[cid] if v2[cid] in ("decreed", "dismissed", "dismissed_default", "ex_parte_decreed") else "other (" + str(v2[cid]) + ")")
        tab[key][0] += 1
        tab[key][1] += cid in hits
    s3 = {"patterns": [n for n, _ in S3_PATTERNS], "contested_v1": len(con), "flagged": len(hits), "rate": len(hits) / len(con),
          "by_v1_tag_and_v2_tag": {f"v1 {a} | v2 {b}": {"n": n, "flagged": f, "rate": f / n} for (a, b), (n, f) in sorted(tab.items(), key=lambda kv: -kv[1][0])},
          "by_v1_tag": {a: {"n": sum(1 for c in con if v1[c] == a), "flagged": sum(1 for c in hits if v1[c] == a)} for a in ("decreed", "dismissed")},
          "by_v2_tag_among_v1_contested": {}}
    for b in sorted({v2[c] for c in con}, key=str):
        ids = [c for c in con if v2[c] == b]
        s3["by_v2_tag_among_v1_contested"][str(b)] = {"n": len(ids), "flagged": sum(1 for c in ids if c in hits)}
    v2con = [c for c in desc if v2[c] in ("decreed", "dismissed") and desc[c].strip()]
    s3["contested_v2_tag"] = {"n": len(v2con), "flagged": sum(1 for c in v2con if c in hits or first_hit_sentence(desc[c], c3)), "by_v2_tag": {t: {"n": sum(1 for c in v2con if v2[c] == t), "flagged": sum(1 for c in v2con if v2[c] == t and first_hit_sentence(desc[c], c3))} for t in ("decreed", "dismissed")}}
    pool = sorted(c for c in hits if v1[c] == "dismissed")
    ex10 = random.Random(f"{SEED}|s3").sample(pool, min(10, len(pool)))
    s3["examples_v1_dismissed_with_a_hit"] = [{"pattern": hits[c][0], "v2_tag": str(v2[c]), "sentence": hits[c][1][:400]} for c in ex10]
    res["S3"] = s3
    (OUT / "s_checks.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    L = ["# S2 and S3 (DEV only; CPU; patterns fixed in the changelog before use)", "", "## S2 explicit-outcome flag: counts by real winner (contested dev descriptions, v1 tag)", "", "| group | descriptions | flagged | rate |", "|---|---|---|---|"]
    for k, d in s2["contested"].items():
        L.append(f"| {k} | {d['n']:,} | {d['flagged']:,} | {pc(d['rate'])} |")
    L.append(f"| ex parte decrees (v1) | {s2['ex_parte_descriptions']['n']:,} | {s2['ex_parte_descriptions']['flagged']:,} | {pc(s2['ex_parte_descriptions']['rate'])} |")
    L += ["", "By pattern: " + "; ".join(f"{k}: {json.dumps(d['by_pattern'])}" for k, d in s2["contested"].items()), "", "## L1 with and without the flagged cases (contested MCC, 95% court-cluster CI)", "", "| model | all contested rows | flagged cases excluded |", "|---|---|---|"]
    f = lambda d: f"{d['mcc']:+.3f} ({d['mcc_ci95'][0]:+.3f} to {d['mcc_ci95'][1]:+.3f})"  # noqa: E731
    fu, fe = s2["L1_full_vs_flagged_excluded"]["full"], s2["L1_full_vs_flagged_excluded"]["flagged_excluded"]
    for k in ("a_case_type_only", "b_case_type_plus_tfidf_description", "d_tfidf_description_only"):
        L.append(f"| {k} | {f(fu[k])} | {f(fe[k])} |")
    L += [f"| n rows | {fu['n']:,} | {fe['n']:,} |", f"| paired b minus a | {fu['b_minus_a']['difference']:+.3f} ({fu['b_minus_a']['ci95'][0]:+.3f} to {fu['b_minus_a']['ci95'][1]:+.3f}) | {fe['b_minus_a']['difference']:+.3f} ({fe['b_minus_a']['ci95'][0]:+.3f} to {fe['b_minus_a']['ci95'][1]:+.3f}) |", "",
          "## S3 possible mis-tagged defaults: contested dev cases whose description mentions plaintiff absence, non-prosecution, default or inaction", "",
          f"v1-contested descriptions: {s3['contested_v1']:,}; with a hit: {s3['flagged']:,} ({pc(s3['rate'])}).", "", "| v1 tag | v2 tag | cases | with a hit | rate |", "|---|---|---|---|---|"]
    for k, d in s3["by_v1_tag_and_v2_tag"].items():
        a, b = k.split(" | ")
        L.append(f"| {a[3:]} | {b[3:]} | {d['n']:,} | {d['flagged']:,} | {pc(d['rate'])} |")
    L += ["", f"v2-contested (v2 tag decreed or dismissed): {s3['contested_v2_tag']['n']:,} cases; with a hit: {s3['contested_v2_tag']['flagged']:,}; by v2 tag: {json.dumps(s3['contested_v2_tag']['by_v2_tag'])}", "",
          "### 10 seeded example sentences (v1 dismissed, with a hit)", ""] + [f"{i}. [{e['pattern'][:40]}; v2 tag {e['v2_tag']}] {e['sentence']}" for i, e in enumerate(s3["examples_v1_dismissed_with_a_hit"], 1)]
    (OUT / "S_CHECKS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
