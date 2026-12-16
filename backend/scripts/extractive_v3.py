"""Cut rule v3 (23 Nov 2026), DEV ONLY. CPU only: no model call, no test case, no answer key, no outcome read. Defined after development results were seen.

v2 (extractive_inputs.discussion_cut) is kept exactly and tried first. v3 adds three fallbacks that apply ONLY where v2 fails (so no v2 input changes):
  F1 guard truncation   v2 found a discussion-start marker but reasoning or outcome language (GUARD_V2) occurs before it: cut at the start of the sentence that holds the EARLIEST
                        guard hit, if at least MIN_INPUT characters precede it.
  F2 evidence boundary  v2 found no marker: cut at the start of the sentence of the first evidence cue (PW/DW witness, Ex. exhibit, examined as, deposed, marked as, sworn, chief
                        examination) that begins at or after MIN_INPUT characters.
  F3 outcome boundary   still nothing (short documents): cut at the start of the sentence of the first wide outcome cue (in the result, resultantly, accordingly, decreed,
                        dismissed, hereby, is ordered, directed to pay, suit is) that begins at or after MIN_INPUT characters.
Every v3 input must pass GUARD_V2 (the strict reasoning/outcome list); a failing text is tried at F1's cut; otherwise the case is excluded, never cut late. Inputs shorter than
MIN_INPUT (600 characters) are excluded. The registered bar is UNCHANGED: >= 85% of winner-task dev cases cut by rule or verified selection, and < 5 of 100 leaky in the human audit.

Run (from backend/):  python -m scripts.extractive_v3 build        -> data_cache/paper1/extractive_v3/ (extractive_inputs.jsonl, COVERAGE_V3.md, coverage_report.json)
                      python -m scripts.extractive_v3 audit-sheet  -> a seeded random 100-input DEV sheet for the author to label by hand (no LLM labelling); key kept private
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")
from scripts import extractive_inputs as EI  # noqa: E402
from scripts.procedural_cue_probe import load_raw  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data_cache"
OUT = DATA / "paper1" / "extractive_v3"
CUT_RULE_V3 = "discussion-start-v3 (23 Nov 2026)"
SEED = 20261123
EVID = re.compile(r"\bP\.?\s?W\.?\s?-?\s?\d+\b|\bD\.?\s?W\.?\s?-?\s?\d+\b|\bExs?\.?\s?[A-Z]\.?\s?-?\s?\d+|\bexamined\s+as\b|\bdeposed\b|\bmarked\s+as\b|\bsworn\b|\bchief\s+examination\b|\bevidence\s+affidavit\b", re.I)
WIDE = re.compile(r"\bin\s+the\s+result\b|\bresultantly\b|\baccordingly\b|\bdecreed\b|\bdismissed\b|\bhereby\b|\bis\s+ordered\b|\bdirected\s+to\s+pay\b|\bsuit\s+is\b", re.I)
SENT_END = re.compile(r"[\.\?\!]\s+|\n")


def sentence_start_before(raw: str, pos: int, window: int = 700) -> int:
    """Index of the start of the sentence that contains `pos` (the end of the previous sentence), or `pos` itself when none is found within the window."""
    lo = max(0, pos - window)
    last = None
    for m in SENT_END.finditer(raw, lo, pos):
        last = m.end()
    return last if last is not None else pos


def guard_pos(raw: str) -> int | None:
    best = None
    for _, rx in EI.GUARD_V2:
        m = rx.search(raw)
        if m and (best is None or m.start() < best):
            best = m.start()
    return best


def first_at_or_after(rx: re.Pattern, raw: str, min_start: int) -> int | None:
    """Start of the first SENTENCE holding a match, where that sentence begins at or after min_start."""
    for m in rx.finditer(raw):
        s = sentence_start_before(raw, m.start())
        if s >= min_start:
            return s
    return None


def build_one_v3(case_id: str, raw: str | None, ending: str | None, v2rec: dict | None = None) -> dict:
    v2 = v2rec or EI.build_one_v2(case_id, raw, ending, None)
    rec = {"case_id": case_id, "ending": ending, "rule": CUT_RULE_V3, "total_chars": len(raw or ""), "v2_method": v2.get("method"), "v2_reason": v2.get("reason")}
    if v2.get("method") in ("rule", "span_selection") and v2.get("text"):
        rec.update({"method": v2["method"], "marker": v2.get("marker"), "kept_chars": v2["kept_chars"], "text": v2["text"], "stage": "v2 (unchanged)"})
        return rec
    rec.update({"method": "failed", "marker": None, "kept_chars": 0, "text": None, "stage": None})
    if not raw or len(raw) < EI.MIN_KEEP:
        rec["reason"] = v2.get("reason") or "no raw text"
        return rec
    reason = v2.get("reason") or ""
    cut, stage = None, None
    if reason.startswith("reasoning"):
        g = guard_pos(raw)
        if g is not None:
            s = sentence_start_before(raw, g)
            if s >= EI.MIN_INPUT:
                cut, stage = s, "F1 guard truncation"
    else:
        s = first_at_or_after(EVID, raw, EI.MIN_INPUT)
        if s is not None:
            cut, stage = s, "F2 evidence boundary"
        else:
            s = first_at_or_after(WIDE, raw, EI.MIN_INPUT)
            if s is not None:
                cut, stage = s, "F3 outcome boundary"
    if cut is None:
        rec["reason"] = f"v2: {reason}; no v3 boundary leaves {EI.MIN_INPUT} characters"
        return rec
    text = raw[:cut].strip()
    hit = EI.guard_hit(text)
    if hit:                                  # a guard phrase survives in the kept text: cut at it (F1) or exclude
        g = guard_pos(text)
        s = sentence_start_before(text, g) if g is not None else 0
        if s >= EI.MIN_INPUT:
            text, stage = text[:s].strip(), stage + " + guard trim"
        else:
            rec["reason"] = f"guard phrase ({hit}) inside the candidate input and nothing clean before it"
            return rec
    if len(text) < EI.MIN_INPUT:
        rec["reason"] = f"input shorter than {EI.MIN_INPUT} characters after the cut"
        return rec
    rec.update({"method": "rule", "marker": stage, "stage": stage, "kept_chars": len(text), "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
                "has_issues": bool(EI.ISSUES.search(text)), "has_evidence": bool(EI.EVIDENCE.search(text)), "has_plaint": bool(EI.PLAINT.search(text)), "has_written_statement": bool(EI.WS.search(text))})
    return rec


def build() -> int:
    pred = json.loads((DATA / "paper1" / "district_dev" / "predictions.json").read_text(encoding="utf-8"))
    v2s = {r["case_id"]: r for r in (json.loads(x) for x in (DATA / "paper1" / "extractive_v2" / "extractive_inputs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    sig = json.loads((DATA / "eval_judgments_with_signals.json").read_text(encoding="utf-8"))
    raw_cases = {r["case_id"]: r for r in sig if isinstance(r, dict) and r.get("case_id")}
    recs = []
    for c in pred["cases"]:
        cid = c["case_id"]
        raw = load_raw(raw_cases[cid]) if cid in raw_cases else None
        r = build_one_v3(cid, raw, c.get("ending"), v2s.get(cid))
        r["state"], r["court"] = c.get("state"), (c.get("court") or "").split(",")[0].strip()
        recs.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "extractive_inputs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    den = [r for r in recs if r["ending"] in ("ex_parte_decreed", "decreed", "dismissed")]
    ok = lambda rs: sum(1 for r in rs if r["method"] != "failed")  # noqa: E731
    stage = collections.Counter(r["stage"] for r in recs if r["method"] != "failed")
    stage_den = collections.Counter(r["stage"] for r in den if r["method"] != "failed")
    v2_ok_den = sum(1 for r in den if r["v2_method"] in ("rule", "span_selection"))
    rep = {"rule": CUT_RULE_V3, "n_dev": len(recs), "cut_all_dev": ok(recs), "share_all_dev": round(ok(recs) / len(recs), 4),
           "winner_task_denominator": {"n": len(den), "cut": ok(den), "share": round(ok(den) / len(den), 4), "v2_cut": v2_ok_den, "v2_share": round(v2_ok_den / len(den), 4), "needed_for_85pct": int(0.85 * len(den) + 0.9999),
                                       "by_stage": dict(stage_den.most_common())},
           "by_stage_all_dev": dict(stage.most_common()), "bar": 0.85, "condition_1_met": ok(den) / len(den) >= 0.85}
    by_end = {}
    for e in sorted({str(r["ending"]) for r in recs}):
        rs = [r for r in recs if str(r["ending"]) == e]
        by_end[e] = {"n": len(rs), "v2_share": round(sum(1 for r in rs if r["v2_method"] in ("rule", "span_selection")) / len(rs), 3), "v3_share": round(ok(rs) / len(rs), 3)}
    rep["by_ending"] = by_end
    kept = sorted(r["kept_chars"] / max(1, r["total_chars"]) for r in recs if r["method"] != "failed")
    rep["median_kept_fraction"] = round(kept[len(kept) // 2], 3)
    rep["rescued_only_by_v3_kept_fraction_median"] = None
    resc = sorted(r["kept_chars"] / max(1, r["total_chars"]) for r in recs if r["method"] != "failed" and r["stage"] != "v2 (unchanged)")
    if resc:
        rep["rescued_only_by_v3_kept_fraction_median"] = round(resc[len(resc) // 2], 3)
    why = collections.Counter(re.sub(r"\(.*?\)", "(...)", r.get("reason") or "") for r in recs if r["method"] == "failed")
    rep["remaining_failure_reasons"] = dict(why.most_common(8))
    # proxy checks (not the human audit): surviving strict-guard phrases (must be 0), and how many inputs still mention the ending or the defendant's absence
    texts = [(r, r["text"]) for r in recs if r["text"]]
    rep["proxy_guard_hits_in_inputs"] = sum(1 for _, t in texts if EI.guard_hit(t))
    ex = re.compile(r"\bex[\s\-]?parte\b|\bset\s+ex\b|\bremained\s+absent\b|\bdid\s+not\s+appear\b|\bcalled\s+absent\b", re.I)
    rep["share_inputs_mentioning_ex_parte_or_absence"] = {"v2_unchanged": round(sum(1 for r, t in texts if r["stage"] == "v2 (unchanged)" and ex.search(t)) / max(1, sum(1 for r, _ in texts if r["stage"] == "v2 (unchanged)")), 3),
                                                         "added_by_v3": round(sum(1 for r, t in texts if r["stage"] != "v2 (unchanged)" and ex.search(t)) / max(1, sum(1 for r, _ in texts if r["stage"] != "v2 (unchanged)")), 3)}
    (OUT / "coverage_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    md = [f"# Cut rule v3 coverage (DEV only, {len(recs):,} cases)", "", "Registered bar (unchanged): at least 85% of winner-task dev cases cut by rule or verified selection, and fewer than 5 of 100 leaky in the human audit (the audit has NOT been done).", "",
          f"* Winner-task cases (ex parte, decreed, dismissed): {len(den):,}. Cut by v2: {v2_ok_den:,} ({100 * v2_ok_den / len(den):.1f}%). Cut by v3: {ok(den):,} ({100 * ok(den) / len(den):.1f}%). Needed for 85%: {rep['winner_task_denominator']['needed_for_85pct']:,}. **Bar on coverage {'MET' if rep['condition_1_met'] else 'NOT MET'}.**",
          f"* All dev cases: v3 cut {ok(recs):,} of {len(recs):,} ({100 * ok(recs) / len(recs):.1f}%).", "", "## Where the v3 inputs come from (winner-task cases)", ""]
    md += [f"* {k}: {v:,}" for k, v in stage_den.most_common()]
    md += ["", "## By ending tag", "", "| ending | n | v2 share | v3 share |", "|---|---|---|---|"] + [f"| {e} | {d['n']:,} | {100 * d['v2_share']:.1f}% | {100 * d['v3_share']:.1f}% |" for e, d in by_end.items()]
    md += ["", "## Remaining failures", ""] + [f"* {k}: {v:,}" for k, v in why.most_common(8)]
    md += ["", f"Proxy checks (not the audit): strict guard phrases surviving in any input: {rep['proxy_guard_hits_in_inputs']}. Share of inputs mentioning ex parte or the defendant's absence: v2 inputs {100 * rep['share_inputs_mentioning_ex_parte_or_absence']['v2_unchanged']:.1f}%, inputs added by v3 {100 * rep['share_inputs_mentioning_ex_parte_or_absence']['added_by_v3']:.1f}%.",
           f"Median kept fraction of the judgment: all inputs {100 * rep['median_kept_fraction']:.1f}%; inputs added by v3 {100 * (rep['rescued_only_by_v3_kept_fraction_median'] or 0):.1f}%."]
    (OUT / "COVERAGE_V3.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("winner_task_denominator", "condition_1_met", "by_stage_all_dev", "proxy_guard_hits_in_inputs", "share_inputs_mentioning_ex_parte_or_absence", "median_kept_fraction", "rescued_only_by_v3_kept_fraction_median")}, indent=1))
    return 0


def audit_sheet() -> int:
    """100 inputs drawn at random (seed fixed) from the v3 inputs of the dev winner-task cases. The sheet shows only the input text and two questions; the ending tag and the v2/v3 stage are NOT on it
    (they go to a private key file). The author labels by hand: 'does the text state or clearly imply how the case ended / who won?' (leaky yes/no) with a quote."""
    recs = [json.loads(x) for x in (OUT / "extractive_inputs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    pool = [r for r in recs if r.get("text") and r["ending"] in ("ex_parte_decreed", "decreed", "dismissed")]
    rng = random.Random(SEED)
    sample = rng.sample(pool, 100)
    priv = Path(__file__).resolve().parents[2] / "annotation" / "private" / "answer_keys"
    priv.mkdir(parents=True, exist_ok=True)
    sheet = Path(__file__).resolve().parents[2] / "annotation" / "extractive_v3_leak_audit.csv"
    with open(sheet, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "input_text", "reveals_outcome (y/n)"])
        for i, r in enumerate(sample, 1):
            w.writerow([i, r["text"], ""])
    (priv / "extractive_v3_leak_audit_KEY_do_not_open_before_judging.json").write_text(json.dumps([{"item": i, "case_id": r["case_id"], "ending": r["ending"], "stage": r["stage"]} for i, r in enumerate(sample, 1)], indent=1), encoding="utf-8")
    print(f"100 inputs -> {sheet}; key (ending and stage, NOT opened) -> {priv}; stage mix of the sample: {dict(collections.Counter(r['stage'] for r in sample))}")
    return 0


def audit_sheet_new() -> int:
    """SUPPLEMENTARY check (23 Nov 2026): 40 inputs drawn at random (seed fixed) ONLY from winner-task dev cases whose v3 input came from a NEW rule (F1, F2 or F3), not from v2.
    Same three-column CSV. The registered audit stays the 100-row sheet; this one is not used for the bar, only to look harder at the new rules."""
    recs = [json.loads(x) for x in (OUT / "extractive_inputs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    frame = [r for r in recs if r.get("text") and r["ending"] in ("ex_parte_decreed", "decreed", "dismissed")]
    pool = [r for r in frame if r["stage"] != "v2 (unchanged)"]
    sample = random.Random(SEED + 1).sample(pool, 40)
    root = Path(__file__).resolve().parents[2]
    priv = root / "annotation" / "private" / "answer_keys"
    priv.mkdir(parents=True, exist_ok=True)
    sheet = root / "annotation" / "extractive_v3_newrules_audit.csv"
    with open(sheet, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "input_text", "reveals_outcome (y/n)"])
        for i, r in enumerate(sample, 1):
            w.writerow([i, r["text"], ""])
    (priv / "extractive_v3_newrules_audit_KEY_do_not_open_before_judging.json").write_text(json.dumps([{"item": i, "case_id": r["case_id"], "ending": r["ending"], "stage": r["stage"]} for i, r in enumerate(sample, 1)], indent=1), encoding="utf-8")
    from scipy.stats import binom

    p_new = len(pool) / len(frame)
    first = random.Random(SEED).sample(frame, 100)
    obs = sum(1 for r in first if r["stage"] != "v2 (unchanged)")
    info = {"frame_winner_task_dev_cases_with_v3_input": len(frame), "new_rule_inputs_in_frame": len(pool), "new_rule_share": round(p_new, 4), "expected_in_100": round(100 * p_new, 1),
            "sd_of_count_in_100": round((100 * p_new * (1 - p_new)) ** 0.5, 2), "observed_in_registered_100_sheet": obs, "P_count_le_observed": round(float(binom.cdf(obs, 100, p_new)), 4),
            "new_sheet_stage_mix": dict(collections.Counter(r["stage"] for r in sample)), "pool_stage_mix": dict(collections.Counter(r["stage"] for r in pool))}
    (OUT / "audit_frame_check.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    raise SystemExit(build() if cmd == "build" else audit_sheet_new() if cmd == "audit-sheet-new" else audit_sheet())
