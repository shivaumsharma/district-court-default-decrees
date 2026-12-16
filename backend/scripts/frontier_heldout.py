"""Paper 1 frontier check, Phase 4: the held-out run and its analysis, exactly as fixed in research/paper/frontier_check/FREEZE.md
(OSF registration osf.io/3xvcd, registered 10 Dec 2026; git tag frontier-freeze-v1).

This is a NEW file on purpose: backend/scripts/frontier_check.py and models.yaml are registered files (their SHA-256 are in the OSF record) and are
imported here unchanged.

  python -X utf8 -m scripts.frontier_heldout plan                          (CPU; builds the 3,932 prompts, prints counts and hashes; no call)
  python -X utf8 -m scripts.frontier_heldout dry --limit 6                 (fake responder, temp cache; tests parsing, resume, limiter)
  python -X utf8 -m scripts.frontier_heldout run --model groq_gpt_oss_120b [--workers 1]   (network; resumable; waits through daily caps)
  python -X utf8 -m scripts.frontier_heldout status                        (counts in the cache per model and condition)
  python -X utf8 -m scripts.frontier_heldout analyse                       (CPU; the registered analysis, only when every row is in)

Rows: the 1,966 H1+H2 fully contested rows in the order of arms_run.build_cases('z_ho'). Prompt A = paper1_bundle.bundle_prompt with the held-out
category line (heldout_apts_score.prior_for(predicted category, dev_priors())), prompt B = arms_run.no_line_prompt. System prompt = paper1_second_run.system_prompt(True).
Rows are interleaved (A then B per row) so a partial run always holds complete pairs.

Cache rule that differs from frontier_check.run_model (FREEZE.md section 4: retries are for transport errors only): a call that ended in a transport failure
(network error, repeated 429 or 5xx) is NOT written to the cache and is tried again on the next pass; an answer that came back but cannot be parsed IS cached
and counts as a parse failure; a non-retryable HTTP error (for example 400 or 413) is cached as a failed row.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import scripts.frontier_check as fc  # noqa: E402  (registered file, unchanged)

MODELS = ("groq_gpt_oss_120b", "nvidia_nemotron_3_ultra")
OUT = fc.CACHE_DIR
REPS = 10000
SEED = 11
EXPECTED_ROWS = 1966
TRANSIENT = ("gave_up_after_retries", "network:")


def build_items():
    import scripts.arms_run as ar
    import scripts.hint_swap_run as hr
    import scripts.paper1_bundle as pb
    import scripts.paper1_second_run as sr

    _hs, rows = hr.held_out_rows()
    prior = {r["case_id"]: r["prior"] for r in rows}
    cases, ta, _ = ar.build_cases("z_ho")
    ids = [c["case_id"] for c in cases]
    assert ids == [r["case_id"] for r in rows] and len(ids) == EXPECTED_ROWS, (len(ids), len(rows))
    system = sr.system_prompt(True)
    items = []
    for c in cases:
        text, amount = ta(c)
        a = pb.bundle_prompt(text, amount, prior[c["case_id"]], None)
        b = ar.no_line_prompt(text, amount)
        assert "CASE TYPE" in a and "CASE TYPE" not in b
        items.append(("A", c["case_id"], a))
        items.append(("B", c["case_id"], b))
    return system, items, rows


def is_transient(res: dict) -> bool:
    err = res.get("error") or ""
    return res.get("content") is None and (err.startswith(TRANSIENT[0]) or err.startswith(TRANSIENT[1]) or err.startswith("http_429") or err.startswith("http_5"))


def run_pass(m: dict, items, system: str, cache: dict, workers: int, fake=None, log=print) -> dict:
    key = "FAKE" if fake else fc.get_key(m["key_env"])
    if not key:
        return {"status": "no_key", "new": 0, "transient": 0}
    lim, lock = fc.Limiter(m, cache), threading.Lock()
    todo = [(c, r, p) for (c, r, p) in items if fc.cache_key(m["provider"], m["model_id"], c, r, system, p) not in cache]
    state = {"new": 0, "transient": 0, "stopped": False}

    def one(it):
        cond, rid, prompt = it
        with lock:
            if state["stopped"] or not lim.budget_left():
                state["stopped"] = True
                return
            lim.wait(len(system + prompt) // 4 + 400)
            lim.note(len(system + prompt) // 4 + 400)
        res = fc.call_model(m, system, prompt, key, fake)
        if is_transient(res):
            with lock:
                state["transient"] += 1
            return
        u = res.get("usage") or {}
        content = res["content"]
        strict, lenient = fc.parse_strict(content), fc.parse_lenient(content)
        ck = fc.cache_key(m["provider"], m["model_id"], cond, rid, system, prompt)
        row = {"key": ck, "provider": m["provider"], "model_id": m["model_id"], "requested_model": m["model_id"], "returned_model": res["returned_model"],
               "condition": cond, "row_id": rid, "prompt_sha256": hashlib.sha256((system + "\n\x00\n" + prompt).encode("utf-8")).hexdigest(),
               "raw": content, "parsed_strict": fc.accept(strict), "parsed_lenient": fc.accept(lenient),
               "tokens_in": u.get("prompt_tokens"), "tokens_out": u.get("completion_tokens"), "finish": res["finish"], "latency_s": res["latency"],
               "json_mode_used": res["json_mode_used"], "error": res["error"], "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "phase": "heldout"}
        fc.append_cache(row)
        with lock:
            cache[ck] = row
            state["new"] += 1
            if state["new"] % 25 == 0:
                log(f"  {m['name']}: {state['new']} new this pass, {len(todo) - state['new']} left, transient failures {state['transient']}")

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, todo))
    return {"status": "daily_budget" if state["stopped"] else "pass_done", "new": state["new"], "transient": state["transient"], "left": len(todo) - state["new"]}


def run_until_done(m: dict, items, system: str, cache: dict, workers: int, fake=None, log=print, max_idle: int = 40) -> dict:
    idle = 0
    while True:
        r = run_pass(m, items, system, cache, workers, fake, log)
        log(json.dumps({"model": m["name"], **r}))
        if r["status"] == "no_key":
            return r
        if r["left"] == 0:
            return {"model": m["name"], "status": "complete"}
        if r["status"] == "daily_budget":
            now = datetime.now(timezone.utc)
            nxt = (now + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
            log(f"  {m['name']}: daily budget used; sleeping until {nxt.isoformat(timespec='minutes')}")
            time.sleep(max(60, (nxt - now).total_seconds()))
            idle = 0
            continue
        idle = idle + 1 if r["new"] == 0 else 0
        if idle >= max_idle:
            return {"model": m["name"], "status": "stopped_no_progress", "left": r["left"]}
        time.sleep(300)


def cmd_plan(_a) -> int:
    system, items, _rows = build_items()
    h = hashlib.sha256(("\n".join(c + "|" + r + "|" + hashlib.sha256((system + p).encode()).hexdigest() for c, r, p in items)).encode()).hexdigest()
    print(json.dumps({"rows": len(items) // 2, "calls_per_model": len(items), "system_chars": len(system), "all_prompts_sha256": h,
                      "first_A_chars": len(items[0][2]), "first_B_chars": len(items[1][2])}))
    return 0


def cmd_dry(a) -> int:
    import tempfile
    fc.CACHE_DIR = Path(tempfile.mkdtemp())
    fc.CACHE = fc.CACHE_DIR / "cache.jsonl"
    system, items, _rows = build_items()
    items = items[: 2 * a.limit]
    cfg = fc.load_config()
    for name in MODELS:
        m = next(x for x in cfg["models"] if x["name"] == name)
        cache: dict = {}
        r1 = run_until_done(m, items, system, cache, 2, fake=fc.fake_responder)
        n1 = len(cache)
        r2 = run_until_done(m, items, system, cache, 2, fake=fc.fake_responder)
        print(name, r1, "cached", n1, "after resume", len(cache), "(must be equal)", r2)
        assert n1 == len(cache) == len(items)
    print("dry OK")
    return 0


def cmd_run(a) -> int:
    cfg = fc.load_config()
    m = next(x for x in cfg["models"] if x["name"] == a.model)
    assert a.model in MODELS, "only the two registered models may be run"
    system, items, _rows = build_items()
    cache = fc.load_cache()
    print(json.dumps({"model": a.model, "calls": len(items), "already_cached": sum(1 for c, r, p in items if fc.cache_key(m["provider"], m["model_id"], c, r, system, p) in cache), "workers": a.workers}), flush=True)
    res = run_until_done(m, items, system, cache, a.workers, log=lambda s: print(s, flush=True))
    print(json.dumps(res), flush=True)
    return 0


def heldout_rows_in_cache(cache: dict, m: dict, system: str, items) -> dict:
    return {(c, r): cache.get(fc.cache_key(m["provider"], m["model_id"], c, r, system, p)) for c, r, p in items}


def cmd_status(_a) -> int:
    system, items, _rows = build_items()
    cache = fc.load_cache()
    cfg = fc.load_config()
    for name in MODELS:
        m = next(x for x in cfg["models"] if x["name"] == name)
        got = heldout_rows_in_cache(cache, m, system, items)
        for cond in ("A", "B"):
            have = [v for (c, _r), v in got.items() if c == cond and v is not None]
            bad = sum(1 for v in have if v["parsed_strict"] is None)
            print(f"{name} {cond}: {len(have)} of {len(items) // 2} cached, strict parse failures {bad}")
    return 0


def cmd_analyse(_a) -> int:
    import scripts.row_set_guard as rsg
    from scripts.paper1_bundle_posthoc import Boot, ci, mcc1
    from scripts.paper_v3_analyses import diff_stats

    system, items, rows = build_items()
    cache = fc.load_cache()
    cfg = fc.load_config()
    import scripts.h2_run_score as h2
    hs, _L, _nx, _pc, _r = h2.rows_for(h2.DIR2, False)
    enc, ctm, _thr, _ = hs.dev_fits()
    ids = [r["case_id"] for r in rows]
    y = np.array([r["y"] for r in rows])
    courts = [r["court"] for r in rows]
    ctb = np.array([bool(ctm.predict(enc.transform(np.array([[r["cat"]]])))[0]) for r in rows])
    per = {}
    for name in MODELS:
        m = next(x for x in cfg["models"] if x["name"] == name)
        got = heldout_rows_in_cache(cache, m, system, items)
        per[name] = got
    # A model whose two sets are not both complete is reported as incomplete (FREEZE.md: no other model fills its rows); only complete models are scored.
    counts = {n: {c: sum(1 for (cc, _r), v in per[n].items() if cc == c and v is not None) for c in ("A", "B")} for n in MODELS}
    done = [n for n in MODELS if all(counts[n][c] == EXPECTED_ROWS for c in ("A", "B"))]
    incomplete = {n: counts[n] for n in MODELS if n not in done}
    if not done:
        print(f"STOP: no model has complete sets: {counts}")
        return 3
    rsg.assert_same_rows({f"{n}|{c}": [r for (cc, r), v in per[n].items() if cc == c and v is not None] for n in done for c in ("A", "B")}, "frontier held-out")
    res: dict = {"models_scored": done, "incomplete_models_rows_cached": incomplete, "rows": EXPECTED_ROWS, "reps": REPS, "seed": SEED, "baseline_mcc": mcc1(y, ctb)}
    preds, valid = {}, {}
    for n in done:
        for c in ("A", "B"):
            p, v = [], []
            for rid, yy in zip(ids, y):
                row = per[n][(c, rid)]
                ok = row["parsed_strict"] is not None
                v.append(ok)
                p.append(bool(row["parsed_strict"]["claimant_prevailed_ai"]) if ok else (not bool(yy)))   # a row with no valid answer counts wrong
            preds[(n, c)], valid[(n, c)] = np.array(p), np.array(v)

    def block(sel, label):
        yy, cc, bb = y[sel], [courts[i] for i in np.where(sel)[0]], ctb[sel]
        bt = Boot(cc, reps=REPS, seed=SEED)
        mb = bt.mcc(yy, bb)
        o = {"n": int(sel.sum()), "clusters": len(set(cc)), "baseline_mcc": mcc1(yy, bb)}
        for n in done:
            pa, pb_ = preds[(n, "A")][sel], preds[(n, "B")][sel]
            ma, mbb = bt.mcc(yy, pa), bt.mcc(yy, pb_)
            o[n] = {"mcc_A": mcc1(yy, pa), "mcc_A_ci95": ci(ma), "mcc_B": mcc1(yy, pb_), "mcc_B_ci95": ci(mbb),
                    "A_minus_baseline": diff_stats(ma - mb, mcc1(yy, pa) - mcc1(yy, bb)), "B_minus_baseline": diff_stats(mbb - mb, mcc1(yy, pb_) - mcc1(yy, bb)),
                    "A_minus_B": {"diff": mcc1(yy, pa) - mcc1(yy, pb_), "ci95": ci(ma - mbb)},
                    "agreement_with_baseline_A": float(np.mean(pa == bb)), "agreement_with_baseline_B": float(np.mean(pb_ == bb)),
                    "beats_case_type_A": bool(ci(ma - mb)[0] > 0)}
        return o

    allrows = np.ones(len(y), dtype=bool)
    res["primary_parse_failures_as_wrong"] = block(allrows, "primary")
    res["parse_failures"] = {f"{n}|{c}": int((~valid[(n, c)]).sum()) for n in done for c in ("A", "B")}
    both = np.logical_and.reduce([valid[(n, c)] for n in done for c in ("A", "B")])
    res["excluding_parse_failures_all_four_valid"] = block(both, "excluding")
    # lenient parse (code fences, text around the JSON): exploratory, reported separately
    lenient = {}
    for n in done:
        for c in ("A", "B"):
            lenient[f"{n}|{c}"] = int(sum(1 for rid in ids if per[n][(c, rid)]["parsed_strict"] is None and per[n][(c, rid)]["parsed_lenient"] is not None))
    res["exploratory_rows_recoverable_by_lenient_parse"] = lenient
    res["finish_not_stop"] = {f"{n}|{c}": int(sum(1 for rid in ids if per[n][(c, rid)]["finish"] != "stop")) for n in done for c in ("A", "B")}
    res["returned_model_differs"] = {f"{n}|{c}": int(sum(1 for rid in ids if per[n][(c, rid)]["returned_model"] not in (None, next(x for x in cfg['models'] if x['name'] == n)['model_id']))) for n in done for c in ("A", "B")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frontier_analysis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    with (OUT / "frontier_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("row_id,court,label,case_type_baseline," + ",".join(f"{n}_{c}_answer,{n}_{c}_valid" for n in done for c in ("A", "B")) + "\n")
        for i, rid in enumerate(ids):
            f.write(f"{rid},{courts[i]},{int(y[i])},{int(ctb[i])}," + ",".join(f"{int(preds[(n, c)][i])},{int(valid[(n, c)][i])}" for n in done for c in ("A", "B")) + "\n")
    f3 = lambda x: f"{x:+.3f}"  # noqa: E731
    L = ["# Frontier check, held-out result (registration osf.io/3xvcd; FREEZE.md v1)", "", f"Rows {EXPECTED_ROWS}; baseline (case type) MCC {f3(res['baseline_mcc'])}. MCC of the model's boolean answer, no threshold tuning; parse failures count as wrong; court-cluster paired bootstrap, {REPS} replicates, seed {SEED}.", ""]
    for key, title in (("primary_parse_failures_as_wrong", "Primary (parse failures counted wrong)"), ("excluding_parse_failures_all_four_valid", "Excluding rows with any parse failure")):
        b = res[key]
        L += [f"## {title}: n {b['n']}, {b['clusters']} courts, baseline {f3(b['baseline_mcc'])}", ""]
        for n in done:
            e = b[n]
            a_, bm, ab = e["A_minus_baseline"], e["B_minus_baseline"], e["A_minus_B"]
            L.append(f"* {n}: MCC A {f3(e['mcc_A'])} ({f3(e['mcc_A_ci95'][0])} to {f3(e['mcc_A_ci95'][1])}), B {f3(e['mcc_B'])} ({f3(e['mcc_B_ci95'][0])} to {f3(e['mcc_B_ci95'][1])}); A minus baseline {f3(a_['diff'])} ({f3(a_['ci95'][0])} to {f3(a_['ci95'][1])}); B minus baseline {f3(bm['diff'])} ({f3(bm['ci95'][0])} to {f3(bm['ci95'][1])}); A minus B {f3(ab['diff'])} ({f3(ab['ci95'][0])} to {f3(ab['ci95'][1])}); agreement with baseline A {100 * e['agreement_with_baseline_A']:.1f}%, B {100 * e['agreement_with_baseline_B']:.1f}%; beats case type in A (lower 95% limit above 0): {e['beats_case_type_A']}.")
        L.append("")
    if incomplete:
        L += ["## Incomplete (not scored)", "", f"Not scored, reported as incomplete: {incomplete} rows cached per condition of {EXPECTED_ROWS}.", ""]
    L += ["## Parse failures (strict), finish reasons and ids", "", f"Strict parse failures: {res['parse_failures']}. Rows recoverable by a lenient parse (exploratory, not used): {res['exploratory_rows_recoverable_by_lenient_parse']}. Finish reason not 'stop': {res['finish_not_stop']}. Returned model id differs from requested: {res['returned_model_differs']}."]
    Path(fc.ROOT / "docs" / "paper" / "FRONTIER_RESULT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    d = sub.add_parser("dry")
    d.add_argument("--limit", type=int, default=6)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--workers", type=int, default=1)
    sub.add_parser("status")
    sub.add_parser("analyse")
    a = ap.parse_args()
    return {"plan": cmd_plan, "dry": cmd_dry, "run": cmd_run, "status": cmd_status, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
