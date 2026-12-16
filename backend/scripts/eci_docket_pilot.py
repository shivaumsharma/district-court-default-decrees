"""eCourtsIndia docket pilot (registered 11 Dec 2026, entry E-DOCKET-PILOT in docs/paper/PREREGISTRATION.md).

Ten Case Detail calls (GET /api/partner/case/{cnr}, Rs 1.50 each at pay-as-you-go, Rs 15 in all) on DEVELOPMENT cases only:
4 fully contested ("kept"), 3 ex parte decreed (disposal field), 3 candidate contested that the strict rule excluded.
Question: are the docket fields that a later H1/H2 label check would need actually filled in for Andhra Pradesh and Telangana
district civil suits, and does the CNR match? It is NOT a label check: ten cases measure nothing, and no number from it goes in a paper.

Privacy: the raw response is never written to disk (it holds party, advocate and judge names). Only derived fields are kept:
counts, booleans, the court's disposal and contested-status codes, decision-date agreement, hearing-purpose keyword counts and
file/markdown lengths. No test id, H1 id or H2 id can be drawn (dev ids only; asserted).

Run from backend/:  python -E -X utf8 -m scripts.eci_docket_pilot <keyfile outside the repo>          # dry run: prints the 10 picks, no call
                    python -E -X utf8 -m scripts.eci_docket_pilot <keyfile> --go                       # makes the 10 calls
Resumable: a CNR already in the output is never called again (a retried call is billed again).
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data_cache"
OUT = DATA / "paper1" / "eci_docket" / "pilot.json"
BASE = "https://webapi.ecourtsindia.com/api/partner/case/"
SEED = 20261211
QUOTA = {"FC_kept": 4, "EXPARTE": 3, "CAND_not_kept": 3}
COST = 1.50
MAX_CALLS = 10
KW = {
    "written_statement": r"written\s+statement|\bw\.?s\.?\b",
    "evidence": r"evidence|cross|chief|p\.?w|d\.?w",
    "ex_parte": r"ex[\s-]?parte",
    "absent_or_default": r"absent|default|not\s+present|called\s+absent",
    "appearance": r"appear",
    "arguments": r"argument",
    "adjourn": r"adjourn",
}


def picks() -> list[tuple[str, str]]:
    man = json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))
    dev, test = set(man["dev_ids"]), set(man["test_ids"])
    fc = json.loads((DATA / "paper1" / "review_fixes" / "fully_contested.json").read_text(encoding="utf-8"))["cases"]
    meta = {m["case_id"]: m for m in json.loads((DATA / "paper1" / "review_fixes" / "ecourts_meta_dev.json").read_text(encoding="utf-8"))}
    sys.path.insert(0, ".")
    import scripts.paper1_district_dev as dd  # noqa: E402
    cases = {c["case_id"]: c for c in dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")}
    ok = lambda i: i in dev and i not in test and i in meta and i in cases  # noqa: E731
    pools = {
        "FC_kept": sorted(i for i, c in fc.items() if ok(i) and c["kept"]),
        "CAND_not_kept": sorted(i for i, c in fc.items() if ok(i) and not c["kept"] and c["v1"] in ("decreed", "dismissed")),
        "EXPARTE": sorted(i for i in cases if ok(i) and (cases[i].get("source") or {}).get("disposal") == "ex_parte_decreed"),
    }
    rng = random.Random(SEED)
    out = []
    for k, n in QUOTA.items():
        out += [(k, i) for i in rng.sample(pools[k], n)]
    assert all(i in dev and i not in test for _, i in out)
    return out


def derive(body: dict, case_id: str) -> dict:
    d = body.get("data", body) if isinstance(body, dict) else {}
    cc = d.get("courtCaseData") or d
    hear = cc.get("historyOfCaseHearings") or []
    bod = cc.get("businessOnDateEntries") or []
    purposes = " ".join(str(h.get("purposeOfListing") or "") for h in hear) + " " + " ".join(str(b.get("nextPurpose") or "") + " " + str(b.get("business") or "") for b in bod)
    files = d.get("files") or []
    if isinstance(files, dict):
        files = list(files.values())
    md = [len((f.get("markdownContent") or "") if isinstance(f, dict) else "") for f in files]
    meta = {m["case_id"]: m for m in json.loads((DATA / "paper1" / "review_fixes" / "ecourts_meta_dev.json").read_text(encoding="utf-8"))}
    our_dec = meta[case_id]["date_of_decision"]
    return {
        "found": bool(cc),
        "top_level_keys": sorted(d.keys())[:40] if isinstance(d, dict) else [],
        "case_keys": sorted(cc.keys())[:80] if isinstance(cc, dict) else [],
        "caseStatus": cc.get("caseStatus"),
        "disposalType": cc.get("disposalType"),
        "disposalTypeRaw": cc.get("disposalTypeRaw"),
        "contestedStatus": cc.get("contestedStatus"),
        "decision_date_matches": (str(cc.get("decisionDate") or "")[:10] == our_dec) if cc.get("decisionDate") else None,
        "n_petitioner_advocates": len(cc.get("petitionerAdvocates") or []),
        "n_respondent_advocates": len(cc.get("respondentAdvocates") or []),
        "n_respondents": len(cc.get("respondents") or []),
        "hearingCount": cc.get("hearingCount"),
        "n_hearing_rows": len(hear),
        "n_business_rows": len(bod),
        "interimOrderCount": cc.get("interimOrderCount"),
        "n_interim_orders": len(cc.get("interimOrders") or []),
        "judgmentCount": cc.get("judgmentCount"),
        "n_files": len(files),
        "n_files_with_markdown": sum(1 for x in md if x > 0),
        "markdown_lengths": md,
        "purpose_keyword_counts": {k: len(re.findall(v, purposes, re.I)) for k, v in KW.items()},
    }


def call(key: str, cnr: str) -> tuple[int, dict]:
    req = urllib.request.Request(BASE + cnr, headers={"Authorization": "Bearer " + key, "Accept": "application/json", "User-Agent": "research-client"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            return e.code, {}


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    keyfile = Path(sys.argv[1]).resolve()
    assert "DigiNyaya" not in str(keyfile), "keep the key file outside the repository"
    go = "--go" in sys.argv
    pk = picks()
    for k, i in pk:
        print(k, i)
    if not go:
        print(f"dry run: {len(pk)} picks, planned cost Rs {len(pk) * COST:.2f}; add --go to call")
        return 0
    key = keyfile.read_text(encoding="utf-8").strip()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"calls": 0, "assumed_inr": 0.0, "rows": {}}
    # 11 Dec 2026: the first --go run made one billed call (FC_kept CASE-ID-WITHHELD) and crashed in derive() before saving.
    # Per the registration (never repeat a call) that case is recorded as lost and counts as a failure under the reading rule.
    lost = "CASE-ID-WITHHELD"
    if lost not in res["rows"]:
        res["rows"][lost] = {"stratum": "FC_kept", "http": 200, "lost": "billed call, crashed before derived fields were saved; not repeated"}
        res["calls"] += 1
        res["assumed_inr"] += COST
    for k, i in pk:
        if i in res["rows"] or res["calls"] >= MAX_CALLS:
            continue
        cnr = i.removeprefix("DC-EVAL-")
        code, body = call(key, cnr)
        res["calls"] += 1
        billed = code == 200
        res["assumed_inr"] += COST if billed else 0.0
        row = {"stratum": k, "http": code}
        if billed:
            try:
                row.update(derive(body, i))
            except Exception as e:  # noqa: BLE001  (never lose a billed call: keep the shape, not the content)
                row["derive_error"] = repr(e)[:200]
                row["shape"] = {k: type(v).__name__ for k, v in (body.get("data", body) if isinstance(body, dict) else {}).items()}
        else:
            row["error"] = ((body or {}).get("error") or {}).get("code") if isinstance(body, dict) else None
        res["rows"][i] = row
        OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(k, i, code, "md files", row.get("n_files_with_markdown"), "resp adv", row.get("n_respondent_advocates"))
        if code in (401, 402, 403):
            print("stopping: auth or credit error")
            break
        time.sleep(1)
    print(f"done: {res['calls']} calls, assumed Rs {res['assumed_inr']:.2f}; output {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
