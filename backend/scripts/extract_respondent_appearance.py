"""Did the respondent (defendant) take part in the case? Read from the PRE-DECISION part of the judgment only.

Why: 53.3% of the corpus ended in an ex parte decree (the defendant never appeared) and the claimant wins 97.3% of those. The evaluation used to
give the pipeline a respondent submission on every case, so it could not tell a contested suit from a default one and argued the merits of both.
A real tool would first ask "is this being contested?". Whether the defendant appeared is known BEFORE judgment (the court records it in its
procedural history), so using it is not leakage; using the ending tag ("ex parte decree"), which describes the outcome, WOULD be circular and is
never an input here.

What it reads: the text before the first decision marker (the same cut as the leakage-free control, scripts/build_leakage_free_control.pre_decision_text).
What it returns per case: appeared = False (strong sign the defendant did not take part), True (defendant filed a defence or led evidence),
or None (unclear or conflicting). None is treated as contested by the evaluation, i.e. exactly the old behaviour: it never invents an ex parte case.

Checks to run before trusting it (the script prints the first):
  * agreement with the ending tag from scripts/tag_disposal.py on the corpus (cases tagged "ex parte decree" should come out appeared=False);
  * a hand check of ~100 rows (in the 200-case ending-tag validation), because both are keyword rules.

Run (from backend/):  python -m scripts.extract_respondent_appearance [--dataset PATH] [--tags data_cache/disposal_tags.json]
Then run the evaluation with  DIGINYAYA_APPEARANCE_PATH=data_cache/respondent_appearance.json
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")

DATA = Path(__file__).resolve().parent.parent / "data_cache"
OUT = DATA / "respondent_appearance.json"

# "ex parte" alone also appears in CONTESTED suits ("ex parte ad interim injunction"), so those are excluded.
_ABSENT = [
    ("ex parte", re.compile(r"\bex[\s\-]?parte\b(?!\s+(?:ad[\s\-]?interim|interim|injunction|stay|order\s+of\s+(?:injunction|stay)))", re.I)),
    ("none appeared", re.compile(r"\bnone\s+(?:has\s+)?(?:appeared|represented)\s+(?:for|on\s+behalf\s+of)\s+(?:the\s+)?(?:defendants?|respondents?|opposite\s+part)", re.I)),
    ("did not appear", re.compile(r"\b(?:defendants?|respondents?)(?:\s+no\.?\s*\d+)?\s+(?:failed\s+to|did\s+not|has\s+not|have\s+not|never)\s+(?:appear|enter\s+(?:an\s+)?appearance|contest|file\s+(?:any\s+|his\s+|her\s+|their\s+)?written\s+statement)", re.I)),
    ("remained absent", re.compile(r"\b(?:remained|called|found|stood)\s+absent\b", re.I)),
    ("no written statement", re.compile(r"\bno\s+written\s+statement\s+(?:was|has\s+been)\s+filed\b|\bwritten\s+statement\s+(?:was|has\s+been)\s+not\s+filed\b|\bright\s+to\s+file\s+(?:the\s+)?written\s+statement\s+(?:was\s+)?(?:closed|forfeited)\b", re.I)),
]
_PRESENT = [
    ("defence witness", re.compile(r"\bDW[\s\-]?\d+\b|\bdefen[cs]e\s+witness(?:es)?\b|\bdefendants?\s+examined\s+(?:himself|herself|themselves)\b", re.I)),
    ("written statement filed", re.compile(r"(?<!not\s)(?<!never\s)\b(?:filed|submitted)\s+(?:his|her|their|its|a|the)?\s*(?:detailed\s+)?written\s+statement\b|(?<!no\s)\bwritten\s+statement\s+(?:was|has\s+been)\s+filed\b", re.I)),
    ("defence evidence", re.compile(r"\bevidence\s+of\s+the\s+defen[cs]e\b|\bdefen[cs]e\s+evidence\b", re.I)),
]


def appearance(text: str | None) -> dict:
    """{'appeared': True|False|None, 'absent': [...], 'present': [...], 'basis': str}. Pre-decision text only."""
    from scripts.build_leakage_free_control import pre_decision_text

    cut = pre_decision_text(text or "", max_fraction=0.6, min_keep=400, min_len=300)
    if cut is None:
        return {"appeared": None, "absent": [], "present": [], "basis": "no usable pre-decision text"}
    t = cut["text"]
    absent = [name for name, rx in _ABSENT if rx.search(t)]
    present = [name for name, rx in _PRESENT if rx.search(t)]
    if absent and not present:
        return {"appeared": False, "absent": absent, "present": present, "basis": cut["reason"]}
    if present and not absent:
        return {"appeared": True, "absent": absent, "present": present, "basis": cut["reason"]}
    return {"appeared": None, "absent": absent, "present": present, "basis": cut["reason"] + (" (conflicting)" if absent and present else "")}


def main() -> int:
    from scripts.build_leakage_free_control import load_raw_text

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(DATA / "eval_judgments_with_signals.json"))
    ap.add_argument("--tags", default=None, help="ending tags (case_id -> tag) from tag_disposal, for the agreement table only")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    cases = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    res: dict[str, dict] = {}
    for c in cases:
        res[c["case_id"]] = appearance(load_raw_text(c))
    Path(args.out).write_text(json.dumps(res), encoding="utf-8")
    ctr = collections.Counter(str(v["appeared"]) for v in res.values())
    print(f"{len(res)} cases -> {args.out}: appeared False {ctr['False']}, True {ctr['True']}, unclear {ctr['None']}")

    if args.tags and Path(args.tags).exists():
        tags = json.loads(Path(args.tags).read_text(encoding="utf-8"))
        tags = tags if isinstance(tags, dict) else {t["case_id"]: t.get("ending") or t.get("tag") for t in tags}
        table: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for cid, v in res.items():
            table[tags.get(cid, "?")][str(v["appeared"])] += 1
        print("\nagreement with the ending tag (an outcome label; used here ONLY to check the extractor):")
        for tag, ctr in sorted(table.items(), key=lambda kv: -sum(kv[1].values())):
            print(f"  {tag:<28} n={sum(ctr.values()):>6}  not appeared {ctr['False']:>6}  appeared {ctr['True']:>6}  unclear {ctr['None']:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
