"""eCourtsIndia docket status for the 40 AUD1 cases outside E-DOCKET-HELDOUT (entry E-DOCKET-AUD1 in docs/paper/PREREGISTRATION.md).

AUD1 (docs/paper/AUD1_DRAW.md) drew 100 held-out cases: 60 fully contested (FC; all 60 already have a docket record from E-DOCKET-HELDOUT)
and 40 decreed or dismissed English judgments that the fully contested rule did NOT keep (NK; none has a docket record). This script
rebuilds the 40 NK ids from the seeded draw in scripts/aud1_draw.py (it never opens the sealed AUD1 key) and makes one Case Detail call
(GET /api/partner/case/{cnr}, Rs 1.50) per case, never repeated. Derived fields go to data_cache/paper1/eci_docket/aud1.json; the full
response (names included) to data_cache/paper1/eci_docket/aud1_raw/ under its CONDITIONS.md (internal academic use only; git-ignored;
never committed, shared or uploaded). Only aggregate counts are printed; per-case results are not compared with the AUD1 readers'
answers until both readers have finished.

Run from backend/:  python -E -X utf8 -m scripts.eci_docket_aud1 plan
                    python -E -X utf8 -m scripts.eci_docket_aud1 run <keyfile> --go
                    python -E -X utf8 -m scripts.eci_docket_aud1 summary
"""
from __future__ import annotations

import collections
import gzip
import json
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, ".")
import scripts.eci_docket_heldout as eh  # noqa: E402  (derive, BASE, COST reused unchanged)

DATA = eh.DATA
P1 = DATA / "paper1"
OUT = P1 / "eci_docket" / "aud1.json"
RAW = P1 / "eci_docket" / "aud1_raw"
REG_TAG = "E-DOCKET-AUD1: "
SPEND_CAP = 75.0
DIRS = {"H1": "heldout_apts", "H2": "heldout_apts2"}
CONDITIONS = """# Conditions for these files (written {when})

Full eCourtsIndia Case Detail responses ({base}{{cnr}}) for Paper 1's registered check E-DOCKET-AUD1 (`docs/paper/PREREGISTRATION.md`):
the 40 AUD1 cases that the fully contested rule did not keep. They contain party and advocate names.
Internal academic use only (eCourtsIndia Terms of Service). Never commit, publish, share or upload these files. Git-ignored with backend/data_cache/.
"""


def nk_rows() -> list[dict]:
    """The 40 NK cases of AUD1, rebuilt exactly as scripts/aud1_draw.py draws them (same frames, same seeds)."""
    random_ids = []
    for name, d in DIRS.items():
        L = json.loads((P1 / d / "case_layers.json").read_text(encoding="utf-8"))
        judg = [r for r in L if r.get("v1") in ("decreed", "dismissed") and r.get("doc_type") == "judgment" and r.get("y") is not None]
        nk = [r for r in judg if not r.get("kept") and r.get("english")]
        ids = sorted(r["case_id"] for r in nk)
        pick = random.Random(f"20261130|aud1|{name}|NK").sample(ids, 20)
        random_ids += [{"set": name, "case_id": i, "cnr": i.removeprefix("HO-")} for i in sorted(pick)]
    assert len({r["cnr"] for r in random_ids}) == 40
    held = {p.name[:-8] for p in eh.RAW.glob("*.json.gz")}
    assert not any(r["case_id"] in held for r in random_ids), "an NK case already has a docket record"
    return random_ids


def registered() -> bool:
    return REG_TAG in eh.REG.read_text(encoding="utf-8")


def cmd_plan() -> int:
    s = nk_rows()
    print(f"NK cases {len(s)} ({collections.Counter(r['set'] for r in s)}), cost Rs {len(s) * eh.COST:.2f}, cap Rs {SPEND_CAP:.0f}; registered: {registered()}")
    return 0


def cmd_run(keyfile: str, go: bool) -> int:
    if not registered():
        print(f"REFUSED: no '{REG_TAG}' entry in PREREGISTRATION.md")
        return 3
    if not go:
        print("add --go (only after the author's go)")
        return 2
    kf = Path(keyfile).resolve()
    assert "DigiNyaya" not in str(kf), "keep the key file outside the repository"
    key = kf.read_text(encoding="utf-8").strip()
    RAW.mkdir(parents=True, exist_ok=True)
    if not (RAW / "CONDITIONS.md").exists():
        (RAW / "CONDITIONS.md").write_text(CONDITIONS.format(when=datetime.now().strftime("%d %b %Y %H:%M"), base=eh.BASE), encoding="utf-8")
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"calls": 0, "assumed_inr": 0.0, "rows": {}}
    for r in nk_rows():
        if r["case_id"] in res["rows"]:
            continue
        if res["assumed_inr"] + eh.COST > SPEND_CAP:
            print("stopping: spend cap")
            break
        req = urllib.request.Request(eh.BASE + r["cnr"], headers={"Authorization": "Bearer " + key, "Accept": "application/json", "User-Agent": "research-client"})
        try:
            with urllib.request.urlopen(req, timeout=120) as h:
                code, body = h.status, json.loads(h.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            code, body = e.code, {}
        except Exception as e:  # noqa: BLE001  (network error: not billed, rerun later)
            print("network error, stopping for a rerun:", repr(e)[:120])
            break
        res["calls"] += 1
        with gzip.open(RAW / f"{r['case_id']}.json.gz", "wt", encoding="utf-8") as f:
            json.dump({"case_id": r["case_id"], "http": code, "fetched": datetime.now().isoformat(timespec="seconds"), "response": body}, f, ensure_ascii=False)
        row = {"set": r["set"], "stratum": "NK", "http": code}
        if code == 200:
            res["assumed_inr"] += eh.COST
            row.update(eh.derive(body))
            row["raw_says_ex_parte"] = bool(eh.EXPARTE_RAW.search(str(row.get("disposalTypeRaw") or "")))
        res["rows"][r["case_id"]] = row
        OUT.write_text(json.dumps(res), encoding="utf-8")
        if code in (401, 402, 403, 429):
            print("stopping on HTTP", code)
            break
        time.sleep(0.7)
    print(f"done: {res['calls']} calls, assumed Rs {res['assumed_inr']:.2f}")
    return cmd_summary()


def cmd_summary() -> int:
    res = json.loads(OUT.read_text(encoding="utf-8"))
    rows = list(res["rows"].values())
    out = {"calls": res["calls"], "assumed_inr": res["assumed_inr"], "http": dict(collections.Counter(r["http"] for r in rows)),
           "contestedStatus": dict(collections.Counter(str(r.get("contestedStatus")) for r in rows)),
           "raw_disposal_says_ex_parte": sum(bool(r.get("raw_says_ex_parte")) for r in rows)}
    print(json.dumps(out, indent=1))
    return 0


def main() -> int:
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        return 1
    if a[0] == "plan":
        return cmd_plan()
    if a[0] == "run":
        return cmd_run(a[1], "--go" in a)
    if a[0] == "summary":
        return cmd_summary()
    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
