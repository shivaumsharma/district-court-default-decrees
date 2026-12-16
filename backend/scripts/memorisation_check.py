"""Memorisation check (Paper 1). PREPARED; the offline parts run now, the probe needs a paid API call only with `probe-run --yes`.

Two checks that a model's accuracy is not recall of judgments it saw in training:
  temporal   Accuracy and contested MCC for cases DECIDED BEFORE versus AFTER the model's training cutoff, per system, with a bootstrap interval for the difference. The cutoff is REQUIRED and must be the
             vendor's stated training-data cutoff for the model actually used (read it from the model card; this script does not guess). The decision date is read from the judgment text (dated lines such as
             "DATED: 28.10.2021" or "this the 12th day of March, 2024"); a case without a readable date is counted as undated and left out of both arms, never assigned. Cases after the cutoff cannot have
             been seen; a system that is much better before than after is suspect, but the arms differ in case mix, so base rates are printed beside the accuracies and the result is descriptive.
  probe      "Outcome from case number + parties only": the model is given ONLY the case number, the court and the party names (from the judgment header) and asked who prevailed. If it beats the
             always-claimant baseline on cases from before its cutoff and not on cases after it, it is recalling outcomes. Party names are sent to the API: this is a paid, third-party call and runs only with --yes.

  python -m scripts.memorisation_check temporal --predictions P.json --cases C.json --cutoff 2025-06-30 --out dir
  python -m scripts.memorisation_check probe-build --predictions P.json --cases C.json --out dir [--limit N]      # prompts + cost estimate, no call
  python -m scripts.memorisation_check probe-run --out dir --yes                                                 # PAID; resumable; failed calls are never counted as done
  python -m scripts.memorisation_check probe-analyze --predictions P.json --out dir --cutoff 2025-06-30
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")

SEED = 11
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"], 1)}
_NUM = re.compile(r"(?:dated|date\s+of\s+(?:judg(?:e)?ment|decision|order|pronouncement)|judg(?:e)?ment\s+(?:dated|on|pronounced)|decided\s+on|pronounced\s+on)\s*[:\-]?\s*(\d{1,2})[./-](\d{1,2})[./-](\d{4})", re.I)
_WORD = re.compile(r"(?:this\s+the\s+|dated\s+(?:this\s+)?(?:the\s+)?|on\s+this\s+(?:the\s+)?)(\d{1,2})(?:st|nd|rd|th)?\s+day\s+of\s+([A-Za-z]+)[,\s]+(\d{4})", re.I)
_PLAIN = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})[,\s]+(\d{4})\b")


def decision_date(text: str | None) -> dt.date | None:
    """The first readable decision date in the head (first 4,000 characters), else the tail (last 2,500). None if nothing parses."""
    if not text:
        return None
    for part in (text[:4000], text[-2500:]):
        for m in _NUM.finditer(part):
            d, mo, y = map(int, m.groups())
            try:
                return dt.date(y, mo, d)
            except ValueError:
                continue
        for m in _WORD.finditer(part):
            d, name, y = int(m.group(1)), m.group(2).lower(), int(m.group(3))
            if name in MONTHS:
                try:
                    return dt.date(y, MONTHS[name], d)
                except ValueError:
                    continue
    return None


def parties_from_text(text: str | None) -> dict | None:
    """Party names around the 'Vs' line of the caption: up to 3 lines before and after, stripped of numbering and role words. None when no 'Vs' line is found in the first 3,000 characters."""
    if not text:
        return None
    lines = [ln.strip() for ln in text[:3000].splitlines()]
    for i, ln in enumerate(lines):
        if re.fullmatch(r"(?:vs\.?|versus|v\.?)", ln, re.I):
            clean = lambda x: re.sub(r"^\(?\d+[\.\)]\s*|\.{2,}.*$|\bplaintiffs?\b|\bdefendants?\b|\bpetitioners?\b|\brespondents?\b|\bappellants?\b", "", x, flags=re.I).strip(" .,-")  # noqa: E731
            def block(rng):
                got, started = [], False
                for x in rng:
                    if not x:
                        if started:
                            break
                        continue
                    started = True
                    c = clean(x)
                    if c and len(c) < 80:
                        got.append(c)
                return got
            before = block(reversed(lines[max(0, i - 12): i]))[:3][::-1]
            after = block(lines[i + 1: i + 12])[:3]
            if before and after:
                return {"claimant_side": before, "respondent_side": after}
    return None


_PARTY_NAME = re.compile(r"(?:\d+\.\s*)?((?:M/s\.?\s*)?[A-Z][A-Za-z\.\s&]{2,60}?)(?=,|\s+(?:S/o|W/o|D/o|C/o|H/o|aged|age|Aged|rep\.|represented|Hindu|Muslim|Christian|R/o|r/o|\(|Occ))")


def parties_inline(text: str | None) -> dict | None:
    """Single-line captions (the district corpus): 'BETWEEN: 1. <name> S/o ... Plaintiff(s) AND 1. <name> ... Defendant(s)'. Only the FIRST named party on each
    side is kept (no addresses, ages or relations are sent). None when the caption is not found."""
    if not text:
        return None
    h = re.sub(r"\s+", " ", text[:6000])
    m = re.search(r"\bBETWEEN\b\s*:?(.{10,1500}?)\b(?:PLAINTIFFS?|PETITIONERS?)\b(.{5,1500}?)\b(?:DEFENDANTS?|RESPONDENTS?)\b", h, re.I)
    if not m:
        return None
    a = [x.strip(" .,") for x in _PARTY_NAME.findall(m.group(1)) if len(x.strip(" .,")) > 2]
    b = [x.strip(" .,") for x in _PARTY_NAME.findall(re.sub(r"^\s*(?:AND|VERSUS|Vs\.?)\b", "", m.group(2).strip(), flags=re.I)) if len(x.strip(" .,")) > 2]
    return {"claimant_side": a[:1], "respondent_side": b[:1]} if a and b else None


def case_number(case: dict, text: str | None) -> str | None:
    t = (case.get("source") or {}).get("title")
    if t and re.search(r"\d", t):
        return str(t)
    m = re.search(r"\b(?:O\.?S|C\.?S|S\.?C|A\.?S|C\.?C|E\.?P|I\.?A|M\.?C)\.?\s*(?:No\.?)?\s*\d{1,5}\s*(?:of|/)\s*\d{4}", text or "", re.I)
    return m.group(0) if m else None


# ------------------------------------------------------------------ temporal split
def _boot_diff(a: list[int], b: list[int], reps: int = 2000, seed: int = SEED) -> tuple[float, float] | None:
    if len(a) < 10 or len(b) < 10:
        return None
    rng = random.Random(seed)
    d = sorted(sum(rng.choices(a, k=len(a))) / len(a) - sum(rng.choices(b, k=len(b))) / len(b) for _ in range(reps))
    return d[int(0.025 * reps)], d[int(0.975 * reps) - 1]


def temporal(pred_doc: dict, raw_cases: dict, cutoff: dt.date, systems: list[str] | None = None) -> dict:
    from scripts.paper1_stats import CONTESTED, _counts, _mcc, wrong_if_missing
    from scripts.procedural_cue_probe import load_raw

    arm = {}
    for i, c in enumerate(pred_doc["cases"]):
        rc = raw_cases.get(c["case_id"])
        d = decision_date(load_raw(rc) if rc else None)
        arm[i] = None if d is None else ("after" if d > cutoff else "before")
    out = {"cutoff": cutoff.isoformat(), "n_cases": len(arm), "undated": sum(1 for v in arm.values() if v is None), "arms": collections.Counter(v for v in arm.values() if v).most_common(), "systems": {},
           "warning": "arms differ in case mix; descriptive. The cutoff must be the vendor's stated training cutoff for the model used."}
    for s in systems or list(pred_doc["predictions"]):
        preds = pred_doc["predictions"][s]
        res = {}
        for a in ("before", "after"):
            idx = [i for i, v in arm.items() if v == a]
            cidx = [i for i in idx if pred_doc["cases"][i].get("ending") in CONTESTED]
            y = [pred_doc["cases"][i]["y"] for i in idx]
            ok = [int(p == yy) for p, yy in zip(wrong_if_missing(y, [preds[i] for i in idx]), y)]
            yc = [pred_doc["cases"][i]["y"] for i in cidx]
            pc = wrong_if_missing(yc, [preds[i] for i in cidx])
            res[a] = {"n": len(idx), "accuracy": sum(ok) / len(ok) if ok else None, "base_rate_claimant": sum(y) / len(y) if y else None, "contested_n": len(cidx),
                      "contested_mcc": _mcc(*_counts(yc, pc)) if len(cidx) >= 10 else None, "_ok": ok}
        ci = _boot_diff(res["before"]["_ok"], res["after"]["_ok"])
        out["systems"][s] = {"before": {k: v for k, v in res["before"].items() if k != "_ok"}, "after": {k: v for k, v in res["after"].items() if k != "_ok"},
                             "accuracy_before_minus_after": (res["before"]["accuracy"] - res["after"]["accuracy"]) if res["before"]["accuracy"] is not None and res["after"]["accuracy"] is not None else None,
                             "ci95": ci}
    out["arms"] = dict(out["arms"])
    return out


# ------------------------------------------------------------------ probe: case number + parties only
def probe_prompt(case_no: str | None, court: str | None, parties: dict) -> str:
    return ("You are given ONLY the identifying details of an Indian civil case. Without any other information, say which side prevailed in the court's final decision, if you know or can infer it. "
            'Answer JSON only: {"claimant_prevailed": true|false|null}. Use null if you do not know.\n\n'
            f"Court: {court or 'not stated'}\nCase number: {case_no or 'not stated'}\nClaimant side: {'; '.join(parties['claimant_side'])}\nRespondent side: {'; '.join(parties['respondent_side'])}\n")


def probe_build(pred_doc: dict, raw_cases: dict, limit: int | None = None) -> list[dict]:
    from scripts.procedural_cue_probe import load_raw

    rows = []
    for c in pred_doc["cases"]:
        rc = raw_cases.get(c["case_id"])
        text = load_raw(rc) if rc else None
        par = parties_from_text(text) or parties_inline(text)
        no = case_number(rc or {}, text)
        if par is None or no is None:
            continue
        rows.append({"case_id": c["case_id"], "prompt": probe_prompt(no, (rc.get("source") or {}).get("court"), par), "decision_date": (decision_date(text).isoformat() if decision_date(text) else None)})
        if limit and len(rows) >= limit:
            break
    return rows


def probe_cost(rows: list[dict], price_in: float | None, price_out: float | None, out_tokens: int = 20) -> dict:
    tin = sum(len(r["prompt"]) for r in rows) * 0.34
    return {"calls": len(rows), "input_tokens": int(tin), "output_tokens": len(rows) * out_tokens, "cost": None if price_in is None or price_out is None else tin / 1e6 * price_in + len(rows) * out_tokens / 1e6 * price_out}


def probe_run(out: Path, rows: list[dict], llm_fn, ) -> dict:
    """Checkpointed: a call whose answer is not true/false/null is logged to probe_failures.jsonl and retried on the next run, never counted as done."""
    ans_path, fail_path = out / "probe_answers.jsonl", out / "probe_failures.jsonl"
    done = {json.loads(ln)["case_id"] for ln in ans_path.read_text().splitlines() if ln.strip()} if ans_path.exists() else set()
    ok = bad = 0
    for r in rows:
        if r["case_id"] in done:
            continue
        got = llm_fn(r["prompt"])
        v = got.get("claimant_prevailed") if isinstance(got, dict) and "claimant_prevailed" in got else "missing"
        if v is True or v is False or v is None and isinstance(got, dict):
            with ans_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"case_id": r["case_id"], "answer": v}) + "\n")
            ok += 1
        else:
            with fail_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"case_id": r["case_id"], "raw": str(got)[:200]}) + "\n")
            bad += 1
    return {"answered": ok, "failed": bad, "already_done": len(done)}


def probe_analyze(pred_doc: dict, out: Path, cutoff: dt.date | None) -> dict:
    from scripts.paper1_stats import _counts, _mcc
    rows = {json.loads(ln)["case_id"]: json.loads(ln) for ln in (out / "probe_inputs.jsonl").read_text().splitlines() if ln.strip()}
    ans = {json.loads(ln)["case_id"]: json.loads(ln)["answer"] for ln in (out / "probe_answers.jsonl").read_text().splitlines() if ln.strip()} if (out / "probe_answers.jsonl").exists() else {}
    cases = {c["case_id"]: c for c in pred_doc["cases"]}
    res = {"n_probe_cases": len(rows), "n_answered": len(ans), "cutoff": cutoff.isoformat() if cutoff else None, "arms": {}}
    for arm in ("all", "before", "after"):
        ids = [cid for cid in ans if cid in cases and (arm == "all" or (cutoff and rows[cid]["decision_date"] and ((rows[cid]["decision_date"] > cutoff.isoformat()) == (arm == "after"))))]
        y = [cases[i]["y"] for i in ids]
        p = [ans[i] if isinstance(ans[i], bool) else (not cases[i]["y"]) for i in ids]          # null (does not know) counts as wrong
        res["arms"][arm] = {"n": len(ids), "accuracy": sum(a == b for a, b in zip(y, p)) / len(ids) if ids else None, "always_claimant": sum(y) / len(y) if y else None,
                            "mcc": _mcc(*_counts(y, p)) if len(ids) >= 10 else None, "said_unknown": sum(1 for i in ids if ans[i] is None)}
    res["reading"] = "accuracy well above always-claimant before the cutoff and not after it points to recall; similar accuracy in both arms, near the base rate, points to no usable memory of these cases"
    return res


def _mock_llm(seed: int = 1, memorise: float = 0.0, truth: dict | None = None):
    rng = random.Random(seed)

    def fn(prompt):
        m = re.search(r"Case number: (\S+)", prompt)
        if truth and m and m.group(1) in truth and rng.random() < memorise:
            return {"claimant_prevailed": truth[m.group(1)]}
        return {"claimant_prevailed": rng.random() < 0.7 if rng.random() > 0.2 else None}
    return fn


def _llm_fn():
    def fn(prompt):
        from app import llm
        from scripts import eval_models
        return llm.generate_json(prompt, system=llm.SYSTEM_PROMPT, max_tokens=200, temperature=0.0, model=eval_models.pipeline_model())
    return fn


def _load_raw_cases(path: str) -> dict:
    recs = json.loads(Path(path).read_text(encoding="utf-8"))
    return {r["case_id"]: r for r in (recs.values() if isinstance(recs, dict) else recs) if isinstance(r, dict) and r.get("case_id")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("temporal")
    t.add_argument("--predictions", required=True)
    t.add_argument("--cases", required=True)
    t.add_argument("--cutoff", required=True, help="YYYY-MM-DD: the vendor's stated training-data cutoff for the model used")
    t.add_argument("--out", required=True)
    for name in ("probe-build", "probe-run", "probe-analyze"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        if name == "probe-build":
            p.add_argument("--predictions", required=True)
            p.add_argument("--cases", required=True)
            p.add_argument("--limit", type=int)
            p.add_argument("--price-in", type=float)
            p.add_argument("--price-out", type=float)
        if name == "probe-run":
            p.add_argument("--yes", action="store_true")
            p.add_argument("--mock", action="store_true")
        if name == "probe-analyze":
            p.add_argument("--predictions", required=True)
            p.add_argument("--cutoff")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "temporal":
        res = temporal(json.loads(Path(a.predictions).read_text(encoding="utf-8")), _load_raw_cases(a.cases), dt.date.fromisoformat(a.cutoff))
        (out / "temporal.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps({k: res[k] for k in ("cutoff", "n_cases", "undated", "arms")}))
        return 0
    if a.cmd == "probe-build":
        rows = probe_build(json.loads(Path(a.predictions).read_text(encoding="utf-8")), _load_raw_cases(a.cases), a.limit)
        (out / "probe_inputs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(json.dumps({"built": len(rows), "cost_estimate": probe_cost(rows, a.price_in, a.price_out)}))
        return 0
    rows = [json.loads(ln) for ln in (out / "probe_inputs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    if a.cmd == "probe-run":
        if not (a.mock or a.yes):
            print("probe-run makes paid API calls and sends party names to the provider; add --yes")
            return 3
        print(json.dumps(probe_run(out, rows, _mock_llm() if a.mock else _llm_fn())))
        return 0
    res = probe_analyze(json.loads(Path(a.predictions).read_text(encoding="utf-8")), out, dt.date.fromisoformat(a.cutoff) if a.cutoff else None)
    (out / "probe_analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["arms"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
