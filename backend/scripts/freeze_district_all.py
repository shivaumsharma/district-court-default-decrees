"""Freeze a dev/test split of ALL district cases (contested and not), stratified by ending tag x state x category. Run once, on the machine that holds the corpus.

Why this exists. `freeze_heldout.py` froze a hash-based split of the CONTESTED cases only (decreed or dismissed); ex parte, compromise, withdrawn, default and untagged cases were
put in neither set. A run on "all judged" cases needs a frozen dev/test boundary for those too, or a later split would be chosen after seeing results. This script:
  1. reads the existing contested manifest (data_cache/heldout_manifest.json) and REUSES its dev/test assignment unchanged (it recomputes the test digest and refuses on a mismatch);
  2. splits every other case within its (ending tag, state, category) stratum: the round(fraction x n) cases with the smallest salted hash go to test (so each stratum has the same test share
     up to rounding, deterministically, independent of row order);
  3. writes data_cache/heldout_manifest_all.json (ids, salt, strata counts, digests) and docs/paper/district_split_freeze.json (counts and digests only, no ids; commit THIS file);
  4. prints the dev/test counts by ending tag, state and category, and the exact commands to commit and tag (`district-split-v1`). The runner refuses to start without that tag.
It never overwrites an existing output without --force. It does not call any model. Cases with no cached judgment text have no ending tag; they are stratum "untagged".

Run (from backend/):  python -m scripts.freeze_district_all
"""
from __future__ import annotations

import os
import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

DATA = Path(__file__).resolve().parent.parent / "data_cache"
FREEZE_DOC = Path(__file__).resolve().parent.parent.parent / "docs" / "paper" / "district_split_freeze.json"
SALT = os.environ.get("PROJ_SPLIT_SALT", "WITHHELD-set-PROJ_SPLIT_SALT")  # real value withheld
CONTESTED = {"decreed", "dismissed"}


def state_of(case: dict) -> str:
    court = (case.get("source") or {}).get("court") or ""
    return court.rsplit(",", 1)[-1].strip() or "unknown"


def stratum(case: dict) -> tuple[str, str, str]:
    return ((case.get("source") or {}).get("disposal") or "untagged", state_of(case), case.get("category") or "unknown")


def _h(salt: str, cid: str) -> str:
    return hashlib.sha256(f"{salt}|{cid}".encode()).hexdigest()


def digest(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def build(cases: list[dict], contested_manifest: dict, fraction: float = 0.3, salt: str = SALT) -> dict:
    """cases: tagged DC-EVAL cases (source.disposal set where text exists). Pure function: no files."""
    old_test, old_dev = set(contested_manifest["test_ids"]), set(contested_manifest["dev_ids"])
    if digest(old_test) != contested_manifest["test_digest"]:
        raise ValueError("the contested manifest's test ids do not match its recorded digest; it has been altered")
    if old_test & old_dev:
        raise ValueError("the contested manifest has ids in both dev and test")
    test, dev = set(), set()
    groups: dict[tuple, list[str]] = collections.defaultdict(list)
    for c in cases:
        cid = c["case_id"]
        if cid in old_test:
            test.add(cid)
        elif cid in old_dev:
            dev.add(cid)
        else:
            groups[stratum(c)].append(cid)
    strata_rows = []
    for key in sorted(groups):
        ids = sorted(groups[key], key=lambda i: _h(salt, i))
        k = round(fraction * len(ids))
        test.update(ids[:k])
        dev.update(ids[k:])
        strata_rows.append({"ending": key[0], "state": key[1], "category": key[2], "n": len(ids), "test": k, "dev": len(ids) - k})
    if test & dev:
        raise ValueError("an id landed in both dev and test")
    ids_all = {c["case_id"] for c in cases}
    if (test | dev) != ids_all:
        raise ValueError("some cases were not assigned")
    return {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "salt": salt, "fraction": fraction, "contested_reused_from": "heldout_manifest.json",
            "contested_test_digest": contested_manifest["test_digest"], "test_ids": sorted(test), "dev_ids": sorted(dev), "test_digest": digest(test), "dev_digest": digest(dev),
            "strata": strata_rows}


def counts(manifest: dict, cases: list[dict]) -> dict:
    by = {c["case_id"]: c for c in cases}
    out: dict[str, dict] = {"ending": {}, "state": {}, "category": {}}
    for split in ("dev", "test"):
        for cid in manifest[f"{split}_ids"]:
            for k, v in zip(("ending", "state", "category"), stratum(by[cid])):
                out[k].setdefault(v, {"dev": 0, "test": 0})[split] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=str(DATA / "eval_judgments.json"))
    ap.add_argument("--cache-dir", default=str(DATA / "indiankanoon"))
    ap.add_argument("--contested-manifest", default=str(DATA / "heldout_manifest.json"))
    ap.add_argument("--fraction", type=float, default=0.3)
    ap.add_argument("--out", default=str(DATA / "heldout_manifest_all.json"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and not a.force:
        print(f"{out} already exists; not overwriting (re-freezing after seeing results defeats the purpose).")
        return 1
    for p in (a.cases, a.contested_manifest):
        if not Path(p).exists():
            print(f"Not found: {p}. This script needs the district corpus and the contested manifest (freeze_heldout) on this machine.")
            return 1
    from scripts.tag_disposal import tag_cases

    cases = [c for c in json.loads(Path(a.cases).read_text(encoding="utf-8")) if str(c.get("case_id", "")).startswith("DC-EVAL-")]
    tagged, _ = tag_cases(cases, Path(a.cache_dir))
    m = build(tagged, json.loads(Path(a.contested_manifest).read_text(encoding="utf-8")), a.fraction)
    out.write_text(json.dumps(m), encoding="utf-8")
    c = counts(m, tagged)
    print(f"All district cases: {len(tagged):,}  ->  dev {len(m['dev_ids']):,}, test {len(m['test_ids']):,}   (test digest {m['test_digest'][:16]})")
    for k in ("ending", "state", "category"):
        print(f"\n{k:16s}{'dev':>8s}{'test':>8s}")
        for v, d in sorted(c[k].items(), key=lambda kv: -(kv[1]['dev'] + kv[1]['test'])):
            print(f"{v:16s}{d['dev']:>8d}{d['test']:>8d}")
    FREEZE_DOC.parent.mkdir(parents=True, exist_ok=True)
    FREEZE_DOC.write_text(json.dumps({"created": m["created"], "salt": m["salt"], "fraction": m["fraction"], "dev_n": len(m["dev_ids"]), "test_n": len(m["test_ids"]),
                                      "test_digest": m["test_digest"], "dev_digest": m["dev_digest"], "contested_test_digest": m["contested_test_digest"],
                                      "manifest_file_sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "counts": c}, indent=1), encoding="utf-8")
    print(f"\nWrote {out} and {FREEZE_DOC}. Now freeze it in git:")
    print(f"  git add {FREEZE_DOC} && git commit -m 'Freeze district dev/test split (all cases)' && git tag district-split-v1 && git push origin district-split-v1")
    print("The dev runner (scripts/paper1_district_dev.py) refuses to run until that tag exists. Do not run any system on the test ids.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
