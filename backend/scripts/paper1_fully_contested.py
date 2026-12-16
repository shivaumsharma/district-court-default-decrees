"""P0 of the 24 Nov 2026 plan: the registered 'fully contested' EVALUATION subset of the contested dev cases. The rule is fixed in docs/paper/PREREGISTRATION.md (24 Nov 01:00 IST entry)
and is not changed after its first run. DEV ONLY, CPU only, no model call, no test case. It is an evaluation filter, never a model input.

Base: dev cases tagged v1 decreed or dismissed, with raw text and a description. Keep a case only if
  (A) the respondent-appearance flag is True;
  (B) a written statement was filed, OR any defendant witness (DW), OR a defendant exhibit series (Ex.B / Ex.D)   [patterns of paper1_m0_scan, full text];
  (C) NO absence cue: none of the pre-decision cue features ex_parte_set, ex_parte_word, absence_phrases > 0, not_represented, ws_not_filed, appearance_false;
      no S3 pattern (paper1_s_checks.S3_PATTERNS) in the description or in the pre-decision raw text; no 'ex parte' anywhere in the full raw text.

Run (from backend/):  python -m scripts.paper1_fully_contested
Output: data_cache/paper1/review_fixes/fully_contested.json (per-case flags, ids only) and FULLY_CONTESTED.md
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
EXPARTE_ANY = re.compile(r"\bex[\s\-]?parte\b|\bexparte\b", re.I)


def kept_from(A: bool, B: bool, cue: dict) -> bool:
    """The registered rule: appeared AND defence filing/evidence AND no absence cue of any kind."""
    return bool(A and B and not any(cue.values()))


def main() -> int:
    import scripts.paper1_district_dev as dd
    from scripts import input_quality as iq
    from scripts.paper1_m0_scan import DW, EX_B, EX_D, WS_FILED
    from scripts.paper1_s_checks import S3_PATTERNS, compiled, first_hit_sentence
    from scripts.procedural_cue_probe import cue_features, is_operative, load_raw, pre_cut, sentences
    from scripts.tag_rule_v2 import classify_disposal_v2

    import os

    os.environ.setdefault("DIGINYAYA_APPEARANCE_PATH", str(DATA / "respondent_appearance.json"))   # the flag file, as in paper1_second_run.setup_retrieval (the first run of this script forgot it: 0 flags, 0 kept)
    cases = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    man = json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))
    assert not ({c["case_id"] for c in cases} & set(man["test_ids"]))
    dd.add_appearance(cases)
    flags = collections.Counter(str(c.get("respondent_appeared")) for c in cases)
    print("appearance flag over all dev cases:", dict(flags))
    assert flags.get("True", 0) > 1000, "the appearance flag file was not loaded"
    c3 = compiled(S3_PATTERNS)
    rows = {}
    for c in cases:
        v1 = (c.get("source") or {}).get("disposal")
        if v1 not in ("decreed", "dismissed"):
            continue
        raw = load_raw(c)
        desc = (c.get("case_description") or "")
        if not raw or len(raw) < 300 or not desc.strip():
            continue
        f = cue_features(raw)
        cut = pre_cut(raw)
        body = ""
        if cut is not None:
            body = " ".join(s for _a, _b, s in sentences(cut[0]) if is_operative(s) is None)
        A = c.get("respondent_appeared") is True
        B_ws, B_dw, B_exbd = bool(WS_FILED.search(raw)), bool(DW.search(raw)), bool(EX_B.search(raw) or EX_D.search(raw))
        B = B_ws or B_dw or B_exbd
        cue = {"ex_parte_set": bool(f["ex_parte_set"]), "ex_parte_word": bool(f["ex_parte_word"]), "absence_phrases": f["absence_phrases"] > 0, "not_represented": bool(f["not_represented"]),
               "ws_not_filed": bool(f["ws_not_filed"]), "appearance_false": bool(f["appearance_false"]),
               "S3_in_description": first_hit_sentence(desc, c3) is not None, "S3_in_pre_decision_text": any(rx.search(body) for _n, rx in c3), "ex_parte_anywhere_in_text": bool(EXPARTE_ANY.search(raw))}
        C = not any(cue.values())
        assert kept_from(A, B, cue) == (A and B and C)
        rows[c["case_id"]] = {"v1": v1, "v2": classify_disposal_v2(iq.doc_text(c)), "y": v1 == "decreed", "A": A, "B": B, "B_ws": B_ws, "B_dw": B_dw, "B_exbd": B_exbd, "C": C, "cue": cue, "kept": A and B and C,
                              "state": ((c.get("source") or {}).get("court") or "").rsplit(",", 1)[-1].strip()}
    n = len(rows)
    kept = {k for k, r in rows.items() if r["kept"]}
    res = {"rule": "fully contested (24 Nov 2026 changelog entry)", "base_contested_dev_cases": n, "kept": len(kept), "kept_share": len(kept) / n,
           "claimant_rate_base": sum(r["y"] for r in rows.values()) / n, "claimant_rate_kept": sum(rows[k]["y"] for k in kept) / max(1, len(kept))}
    res["condition_failures"] = {"A defendant appeared fails": sum(not r["A"] for r in rows.values()), "B defence filing or evidence fails": sum(not r["B"] for r in rows.values()), "C an absence cue present": sum(not r["C"] for r in rows.values()),
                                 "A and B hold (before C)": sum(r["A"] and r["B"] for r in rows.values())}
    res["absence_cue_counts"] = {k: sum(r["cue"][k] for r in rows.values()) for k in next(iter(rows.values()))["cue"]}
    res["removed_by_v1_tag"] = {t: {"n": sum(r["v1"] == t for r in rows.values()), "kept": sum(r["v1"] == t and r["kept"] for r in rows.values()), "removed": sum(r["v1"] == t and not r["kept"] for r in rows.values())} for t in ("decreed", "dismissed")}
    v2t = collections.Counter(r["v2"] for r in rows.values())
    res["by_v2_tag"] = {str(t): {"n": nn, "kept": sum(r["v2"] == t and r["kept"] for r in rows.values()), "removed": sum(r["v2"] == t and not r["kept"] for r in rows.values()),
                                "claimant_rate_of_kept": (sum(rows[k]["y"] for k in kept if rows[k]["v2"] == t) / max(1, sum(rows[k]["v2"] == t for k in kept)))} for t, nn in v2t.most_common()}
    res["tag_disagreement_v1_v2"] = {"n": sum(r["v1"] != r["v2"] for r in rows.values()), "kept": sum(r["v1"] != r["v2"] and r["kept"] for r in rows.values())}
    res["by_state"] = {s: {"n": sum(r["state"] == s for r in rows.values()), "kept": sum(r["state"] == s and r["kept"] for r in rows.values()),
                           "claimant_rate_kept": sum(r["y"] for r in rows.values() if r["state"] == s and r["kept"]) / max(1, sum(r["state"] == s and r["kept"] for r in rows.values()))} for s in sorted({r["state"] for r in rows.values()})}
    # the registered scoring rows (3,563 contested rows of the dev table) inside the subset
    import scripts.paper1_review_fixes as rf

    v, _ctx = rf.load_view("v1")
    reg = [r["case_id"] for r in v if r["ending"] in rf.an.CONTESTED]
    res["registered_contested_rows"] = {"n": len(reg), "in_pool": sum(i in rows for i in reg), "kept": sum(i in kept for i in reg), "claimant_rate_kept": sum(rows[i]["y"] for i in reg if i in kept) / max(1, sum(i in kept for i in reg)),
                                        "claimant_rate_all": sum(rows[i]["y"] for i in reg if i in rows) / max(1, sum(i in rows for i in reg))}
    (OUT / "fully_contested.json").write_text(json.dumps({"summary": res, "cases": rows}, indent=0), encoding="utf-8")
    pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    L = ["# P0: the fully contested evaluation subset (DEV; rule fixed in the changelog before this run)", "",
         f"Base: {n:,} contested dev cases (v1 decreed or dismissed). **Kept: {len(kept):,} ({pc(res['kept_share'])}).** Claimant rate: base {pc(res['claimant_rate_base'])}, kept {pc(res['claimant_rate_kept'])}.", "",
         "## Why cases are removed", ""] + [f"* {k}: {v:,}" for k, v in res["condition_failures"].items()] + ["", "Absence-cue counts (a case can carry several):", ""] + [f"* {k}: {v:,}" for k, v in res["absence_cue_counts"].items()] + ["", "## Removed from each ending tag", "", "| v1 tag | cases | kept | removed |", "|---|---|---|---|"]
    for t, d in res["removed_by_v1_tag"].items():
        L.append(f"| {t} | {d['n']:,} | {d['kept']:,} | {d['removed']:,} ({pc(d['removed'] / d['n'])}) |")
    L += ["", "| v2 tag (of the same cases) | cases | kept | removed | claimant rate of kept |", "|---|---|---|---|---|"]
    for t, d in res["by_v2_tag"].items():
        L.append(f"| {t} | {d['n']:,} | {d['kept']:,} | {d['removed']:,} | {pc(d['claimant_rate_of_kept'])} |")
    L += ["", f"v1 and v2 tags disagree on {res['tag_disagreement_v1_v2']['n']:,} cases; {res['tag_disagreement_v1_v2']['kept']:,} of them are kept.", "", "## By state", "", "| state | cases | kept | claimant rate of kept |", "|---|---|---|---|"]
    for s, d in res["by_state"].items():
        L.append(f"| {s} | {d['n']:,} | {d['kept']:,} | {pc(d['claimant_rate_kept'])} |")
    rr = res["registered_contested_rows"]
    L += ["", f"Registered scoring rows (the 3,563 contested rows of the dev table): {rr['kept']:,} are in the subset; claimant rate {pc(rr['claimant_rate_kept'])} (all registered contested rows: {pc(rr['claimant_rate_all'])})."]
    (OUT / "FULLY_CONTESTED.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
