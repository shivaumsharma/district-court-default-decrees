"""eCourtsIndia docket check of the H1/H2 labels (entry E-DOCKET-HELDOUT in docs/paper/PREREGISTRATION.md).

NOT REGISTERED YET. `--go` refuses to run until the entry text is appended to docs/paper/PREREGISTRATION.md and the author has said go.

Narrowed on 14 Dec 2026 (author's go; registration entry E-DOCKET-HELDOUT in docs/paper/PREREGISTRATION.md): one GET /api/partner/case/{cnr}
(Case Detail, Rs 1.50) for each of the 1,966 ANSWERED fully contested H1 and H2 rows (629 + 1,337), the rows behind the headline. The ex parte
and excluded-candidate strata of the 11 Dec draft are dropped (Paper 2's E-DOCKET-P2 covers the ex parte question on dev cases).
Kept per case: derived fields in data_cache/paper1/eci_docket/heldout.json, and the full response (names included) as one gzip file per case
in data_cache/paper1/eci_docket/raw/ under raw/CONDITIONS.md (author decision 14 Dec 2026: internal academic use only; never committed,
shared or uploaded). Resumable; a CNR already held is never called again.

Run from backend/:  python -E -X utf8 -m scripts.eci_docket_heldout plan                      # counts, cost, checks; no call
                    python -E -X utf8 -m scripts.eci_docket_heldout run <keyfile> --go        # only after registration and the author's go
                    python -E -X utf8 -m scripts.eci_docket_heldout analyse                   # registered descriptive analysis
"""
from __future__ import annotations

import collections
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data_cache"
OUT = DATA / "paper1" / "eci_docket" / "heldout.json"
REG = Path(__file__).resolve().parents[2] / "docs" / "paper" / "PREREGISTRATION.md"
REG_TAG = "E-DOCKET-HELDOUT: "
BASE = "https://webapi.ecourtsindia.com/api/partner/case/"
SEED = 20261212
COST = 1.50
SPEND_CAP = 3000.0
RAW = DATA / "paper1" / "eci_docket" / "raw"
EXPARTE_RAW = re.compile(r"ex[\s\-.]*parte", re.I)
REPS = 10000
CONTESTED = ("decreed", "dismissed")
KW = {
    "written_statement": r"written\s+statement|\bw\.?s\.?\b",
    "defence_evidence": r"d\.?w\.?\s*\d|defen[cs]e\s+evidence|respondent'?s?\s+evidence|defendant'?s?\s+evidence|\bd\.?\s*e\b",
    "evidence_any": r"evidence|cross|chief|p\.?w|d\.?w",
    "ex_parte": r"ex[\s-]?parte",
    "absent_or_default": r"absent|default|not\s+present",
}


def layers(d: str) -> list[dict]:
    return [x for x in json.loads((DATA / "paper1" / d / "case_layers.json").read_text(encoding="utf-8")) if x.get("doc_type") == "judgment"]


def sample() -> list[dict]:
    """The 1,966 answered fully contested rows, in the order pooled_rows() builds them (H1 then H2)."""
    test = {i.removeprefix("DC-EVAL-") for i in json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))["test_ids"]}
    dev = {i.removeprefix("DC-EVAL-") for i in json.loads((DATA / "heldout_manifest_all.json").read_text(encoding="utf-8"))["dev_ids"]}
    fc = set()
    for d in ("heldout_apts", "heldout_apts2"):
        fc |= {x["case_id"] for x in layers(d) if x.get("v1") in CONTESTED and x.get("kept") and x.get("y") is not None}
    out = [{"set": r["set"], "stratum": "FC", "case_id": r["id"], "cnr": r["id"].removeprefix("HO-")} for r in pooled_rows()]
    for r in out:
        assert r["case_id"] in fc and r["cnr"] not in test and r["cnr"] not in dev, r["case_id"]
        assert re.fullmatch(r"[A-Z]{2}[A-Z0-9]{4}\d{10}", r["cnr"]), r["cnr"]
    assert len({r["cnr"] for r in out}) == len(out) == 1966
    return out


def save_raw(case_id: str, code: int, body) -> None:
    import gzip
    from datetime import datetime
    from scripts.eci_docket_p2 import CONDITIONS
    RAW.mkdir(parents=True, exist_ok=True)
    c = RAW / "CONDITIONS.md"
    if not c.exists():
        c.write_text(CONDITIONS.format(when=datetime.now().strftime("%d %b %Y %H:%M"), base=BASE).replace(
            "for Paper 2's\n  registered docket check E-DOCKET-P2 (`research/paper2/PREREGISTRATION.md`), main run only (the 10 pilot cases and Paper 1's 10\n  pilot cases were stored as derived fields only).",
            "for Paper 1's\n  registered docket check E-DOCKET-HELDOUT (`docs/paper/PREREGISTRATION.md`); Paper 1's 10 pilot cases were stored as derived fields only."), encoding="utf-8")
    rec = {"case_id": case_id, "http": code, "fetched": datetime.now().isoformat(timespec="seconds"), "response": body}
    with gzip.open(RAW / f"{case_id}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False)


def derive(body: dict) -> dict:
    d = body.get("data", body) if isinstance(body, dict) else {}
    cc = d.get("courtCaseData") or {}
    hear = cc.get("historyOfCaseHearings") or []
    bod = cc.get("businessOnDateEntries") or []
    text = " ".join(str(h.get("purposeOfListing") or "") for h in hear if isinstance(h, dict)) + " " + " ".join(
        str(b.get("nextPurpose") or "") + " " + str(b.get("business") or "") for b in bod if isinstance(b, dict))
    return {
        "found": bool(cc),
        "contestedStatus": cc.get("contestedStatus"),
        "disposalType": cc.get("disposalType"),
        "disposalTypeRaw": cc.get("disposalTypeRaw"),
        "caseStatus": cc.get("caseStatus"),
        "hearingCount": cc.get("hearingCount"),
        "n_hearing_rows": len(hear),
        "n_respondent_advocates": len(cc.get("respondentAdvocates") or []),
        "kw": {k: bool(re.search(v, text, re.I)) for k, v in KW.items()},
    }


def registered() -> bool:
    return REG_TAG in REG.read_text(encoding="utf-8")


def cmd_plan() -> int:
    s = sample()
    c = collections.Counter((r["set"], r["stratum"]) for r in s)
    print(json.dumps({f"{a} {b}": n for (a, b), n in sorted(c.items())}, indent=1))
    print(f"total calls {len(s)}, planned cost Rs {len(s) * COST:,.2f} (cap Rs {SPEND_CAP:,.0f}); registered: {registered()}")
    return 0


def cmd_run(keyfile: str, go: bool) -> int:
    if not registered():
        print("REFUSED: entry E-DOCKET-HELDOUT is not in PREREGISTRATION.md yet")
        return 3
    if not go:
        print("add --go (only after the author's go)")
        return 2
    kf = Path(keyfile).resolve()
    assert "DigiNyaya" not in str(kf), "keep the key file outside the repository"
    key = kf.read_text(encoding="utf-8").strip()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"calls": 0, "assumed_inr": 0.0, "rows": {}}
    for r in sample():
        if r["case_id"] in res["rows"]:
            continue
        if res["assumed_inr"] + COST > SPEND_CAP:
            print("stopping: spend cap")
            break
        req = urllib.request.Request(BASE + r["cnr"], headers={"Authorization": "Bearer " + key, "Accept": "application/json", "User-Agent": "research-client"})
        try:
            with urllib.request.urlopen(req, timeout=120) as h:
                code, body = h.status, json.loads(h.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            code, body = e.code, {}
        except Exception as e:  # noqa: BLE001  (network error: not billed, retry on the next run)
            print("network error, stopping for a rerun:", repr(e)[:120])
            break
        res["calls"] += 1
        row = {"set": r["set"], "stratum": r["stratum"], "http": code}
        save_raw(r["case_id"], code, body)
        if code == 200:
            res["assumed_inr"] += COST
            try:
                row.update(derive(body))
                row["raw_says_ex_parte"] = bool(EXPARTE_RAW.search(str(row.get("disposalTypeRaw") or "")))
            except Exception as e:  # noqa: BLE001
                row["derive_error"] = repr(e)[:200]
        res["rows"][r["case_id"]] = row
        OUT.write_text(json.dumps(res), encoding="utf-8")
        if code in (401, 402, 403, 429):
            print("stopping on HTTP", code)
            break
        if res["calls"] % 100 == 0:
            print(res["calls"], "calls, Rs", round(res["assumed_inr"], 2), flush=True)
        time.sleep(0.7)
    print(f"done: {res['calls']} calls, assumed Rs {res['assumed_inr']:.2f}")
    return 0


def court_boot(flags: list[tuple[str, bool]], seed: int = 11) -> tuple[float, float, float]:
    by = collections.defaultdict(list)
    for c, f in flags:
        by[c].append(f)
    courts = sorted(by)
    rng = np.random.default_rng(seed)
    est = sum(f for _, f in flags) / len(flags)
    vals = []
    for _ in range(REPS):
        pick = rng.integers(0, len(courts), len(courts))
        k = sum(sum(by[courts[j]]) for j in pick)
        n = sum(len(by[courts[j]]) for j in pick)
        vals.append(k / n)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)


def pooled_rows() -> list[dict]:
    """The registered H1+H2 answered fully contested rows (629 + 1,337) with the frozen prompt's probability, case type's answer and
    the category, built exactly as scripts.h2_run_score.cmd_analyse builds them (same rows, checkpoints, dev fits and threshold)."""
    sys.path.insert(0, ".")
    import scripts.h2_run_score as h2  # noqa: E402

    hs, _L2, _x2, pcat2, rows2 = h2.rows_for(h2.DIR2, False)
    _hs, _L1, _x1, pcat1, rows1 = h2.rows_for(h2.DIR1, False)
    enc, ctm, thr, _ = hs.dev_fits()
    out = []
    for rows, pcat, ck, tag in ((rows1, pcat1, h2.dd.Checkpoint(h2.OUT1 / "chh2_checkpoint.jsonl"), "H1"), (rows2, pcat2, h2.dd.Checkpoint(h2.OUT2 / "chh2_checkpoint.jsonl"), "H2")):
        for d in rows:
            z = ck.get("C", d["case_id"])
            assert isinstance(z, dict) and z.get("claimant_win_probability") is not None, d["case_id"]
            cat = pcat[d["case_id"]]
            out.append({"id": d["case_id"], "set": tag, "y": bool(d["y"]), "court": d["complex"], "cat": cat,
                        "pred": float(z["claimant_win_probability"]) > thr,
                        "ctb": bool(ctm.predict(enc.transform(np.array([[str(cat)]])))[0])})
    assert (sum(r["set"] == "H1" for r in out), sum(r["set"] == "H2" for r in out)) == (629, 1337)
    return out


def mcc_diff(R: list[dict]) -> dict:
    sys.path.insert(0, ".")
    from scripts.paper1_bundle_posthoc import Boot, mcc1  # noqa: E402
    from scripts.paper_v3_analyses import diff_stats  # noqa: E402

    y = np.array([r["y"] for r in R]); pred = np.array([r["pred"] for r in R]); base = np.array([r["ctb"] for r in R])
    bt = Boot([r["court"] for r in R], reps=REPS)
    b1, b0 = bt.mcc(y, pred), bt.mcc(y, base)
    s = diff_stats(b1 - b0, mcc1(y, pred) - mcc1(y, base))
    return {"n": len(R), "courts": len({r["court"] for r in R}), "prompt_mcc": mcc1(y, pred), "case_type_mcc": mcc1(y, base),
            "diff": s["diff"], "ci95": s["ci95"], "upper_one_sided_95": s["upper_one_sided_95"]}


def cmd_check_headline() -> int:
    """Run before any docket data exists: the sensitivity code must reproduce the registered pooled headline (-0.009, upper about +0.013)."""
    m = mcc_diff(pooled_rows())
    print(json.dumps(m, indent=1))
    ok = abs(m["diff"] - (-0.009)) < 0.0015 and abs(m["upper_one_sided_95"] - 0.013) < 0.003
    print("reproduces the registered pooled headline:", ok)
    return 0 if ok else 1


def sensitivity(res: dict) -> dict:
    """Registered rule: the headline changes only if, on answered FC rows whose docket says CONTESTED, the upper one-sided 95% limit
    exceeds +0.05 or the 95% interval lies wholly above zero. Labels are never changed."""
    R = pooled_rows()
    sub = [r for r in R if (res.get(r["id"]) or {}).get("contestedStatus") == "CONTESTED"]
    full, part = mcc_diff(R), (mcc_diff(sub) if len(sub) >= 100 else {"n": len(sub), "not_scored": "fewer than 100 rows"})
    changes = bool(part.get("upper_one_sided_95", -1) > 0.05 or (part.get("ci95") or [-1, -1])[0] > 0)
    return {"all_answered_fc": full, "docket_contested_subset": part, "headline_changes": changes,
            "unmatched_answered_rows": sum(1 for r in R if r["id"] not in res)}


def cmd_analyse() -> int:
    res = json.loads(OUT.read_text(encoding="utf-8"))["rows"]
    sys.path.insert(0, ".")
    import scripts.h2_run_score as h2  # noqa: E402

    cat_of = {r["id"]: r["cat"] for r in pooled_rows()}
    complex_of = {}
    for d in ("heldout_apts", "heldout_apts2"):
        complex_of.update({x["case_id"]: x.get("complex") for x in layers(d)})
    report = {}
    v1_of = {}
    for d in ("heldout_apts", "heldout_apts2"):
        v1_of.update({x["case_id"]: x.get("v1") for x in layers(d)})
    for st, target in (("FC", "CONTESTED"),):
        rows = [(i, r) for i, r in res.items() if r["stratum"] == st]
        miss = [i for i, r in rows if r.get("contestedStatus") not in ("CONTESTED", "UNCONTESTED")]
        known = [(complex_of.get(i), r["contestedStatus"] == target) for i, r in rows if r.get("contestedStatus") in ("CONTESTED", "UNCONTESTED")]
        e = court_boot(known) if known else (None, None, None)
        report[st] = {"rows": len(rows), "missing_or_other": len(miss), f"share_{target}": e,
                      "by_set": {s: sum(1 for i, r in rows if r["set"] == s and r.get("contestedStatus") == target) for s in ("H1", "H2")},
                      "ws_or_defence_evidence_given_CONTESTED": sum(1 for _, r in rows if r.get("contestedStatus") == "CONTESTED" and ((r.get("kw") or {}).get("written_statement") or (r.get("kw") or {}).get("defence_evidence"))),
                      }
        if st == "FC":
            # by predicted category (answered rows only: unanswered rows have no extract and so no predicted category)
            for lab, pick in (("debt_recovery", lambda c: c == h2.DEBT), ("other", lambda c: c is not None and c != h2.DEBT)):
                kn = [(complex_of.get(i), r["contestedStatus"] == target) for i, r in rows if pick(cat_of.get(i)) and r.get("contestedStatus") in ("CONTESTED", "UNCONTESTED")]
                report[st][f"share_{target}_{lab}"] = court_boot(kn) if kn else None
            per_court = collections.defaultdict(lambda: [0, 0])
            for i, r in rows:
                if r.get("contestedStatus") in ("CONTESTED", "UNCONTESTED"):
                    per_court[complex_of.get(i)][0] += r["contestedStatus"] == target
                    per_court[complex_of.get(i)][1] += 1
            shares = [k / n for k, n in per_court.values() if n >= 5]
            report[st]["court_spread_share_CONTESTED_courts_with_5plus"] = {"courts": len(shares), "p10_p50_p90": [float(x) for x in np.percentile(shares, [10, 50, 90])] if shares else None}
            lo = (report[st][f"share_{target}"] or (None, None, None))[1]
            report[st]["reading_rule"] = "(1) cross-source support" if lo is not None and lo >= 0.80 else "(2) limitation"
            ok = [r for _, r in rows if r.get("http") == 200]
            report[st]["raw_disposal_says_ex_parte"] = sum(bool(r.get("raw_says_ex_parte")) for r in ok)
            report[st]["cross_table_status_by_raw_ex_parte"] = {f"{s_}|raw_ex_parte={x}": sum(1 for r in ok if str(r.get("contestedStatus")) == s_ and bool(r.get("raw_says_ex_parte")) == x)
                                                               for s_ in ("CONTESTED", "UNCONTESTED", "None") for x in (True, False)}

            def dk(r):
                t = (str(r.get("disposalType") or "") + " " + str(r.get("disposalTypeRaw") or "")).upper()
                return "dismissed" if "DISMISS" in t else ("decree" if ("DECREE" in t or "ALLOWED" in t or "JUDG" in t) else "other_or_missing")
            report[st]["our_ending_vs_docket_disposal"] = {v: dict(collections.Counter(dk(r) for i, r in rows if r.get("http") == 200 and v1_of.get(i) == v)) for v in CONTESTED}
            report[st]["http_not_200"] = sum(1 for _, r in rows if r.get("http") != 200)
    report["sensitivity"] = sensitivity(res)
    print(json.dumps(report, indent=1, default=str))
    return 0


def cmd_rederive() -> int:
    import gzip
    res = json.loads(OUT.read_text(encoding="utf-8"))["rows"]
    n = same = 0
    for p_ in sorted(RAW.glob("*.json.gz")):
        with gzip.open(p_, "rt", encoding="utf-8") as f:
            rec = json.load(f)
        row = res.get(rec["case_id"])
        if not row or rec["http"] != 200:
            continue
        n += 1
        d = derive(rec["response"])
        d["raw_says_ex_parte"] = bool(EXPARTE_RAW.search(str(d.get("disposalTypeRaw") or "")))
        same += all(row.get(k) == v for k, v in d.items())
    print(f"raw files with HTTP 200: {n}; derived fields identical to the stored run: {same}")
    return 0 if n == same else 1


def main() -> int:
    a = sys.argv[1:]
    if not a or a[0] == "plan":
        return cmd_plan()
    if a[0] == "run":
        return cmd_run(a[1], "--go" in a)
    if a[0] == "analyse":
        return cmd_analyse()
    if a[0] == "check-headline":
        return cmd_check_headline()
    if a[0] == "rederive":
        return cmd_rederive()
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
