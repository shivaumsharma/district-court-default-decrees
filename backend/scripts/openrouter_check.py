"""Paper 1: a closed frontier model (Google Gemini 4 Carbon) through OpenRouter, on N1's exact rows and prompts.
Written 17 Dec 2026 before any call. Config: research/paper/openrouter_check/models.yaml.

Reuses, unchanged (registered N1 files are imported, never edited):
  scripts.frontier_check    dev_items (N1's 20 development pilot rows, seed 11), cache_key, parse_strict / parse_lenient / accept, run_model, Limiter
  scripts.frontier_heldout  build_items (the 1,966 H1+H2 rows, prompts A and B, N1's order and hashes), run_until_done (resumable held-out loop)
The request body is N1's (frontier_check.call_model) plus three OpenRouter fields, checked by `dry`:
  reasoning {effort: low, exclude: true}   thinking cannot be switched off on Gemini 4; low is the lowest effort
  provider  {data_collection: deny, zdr: true, allow_fallbacks: false}   no provider that stores or trains on prompts
  usage     {include: true}                 OpenRouter returns the billed cost with every answer
Answers go to backend/data_cache/paper1/openrouter/cache.jsonl in N1's row format (git-ignored). A side log, call_log.jsonl, keeps per call the
prompt hash, the provider that served it, the returned model and the full usage (cost, reasoning tokens); it holds no prompt or answer text.

  python -E -X utf8 -m scripts.openrouter_check plan                 (no network: rows, prompt hashes, projected costs, registration state)
  python -E -X utf8 -m scripts.openrouter_check dry                  (no network: request body against N1's, trial and held-out flows on fake answers)
  python -E -X utf8 -m scripts.openrouter_check key                  (free metadata call: the key's spending limit and what is left; sends no data)
  python -E -X utf8 -m scripts.openrouter_check trial --go           (20 dev rows, the conditions the author sets in trial_conditions; refuses until
                                                                      E-OPENROUTER-TRIAL is in the log and trial_conditions is set)
  python -E -X utf8 -m scripts.openrouter_check report               (trial feasibility from stored answers, plus a descriptive dev score: the three ways
                                                                      below and the shown-rate count; no call)
  python -E -X utf8 -m scripts.openrouter_check heldout --go         (1,966 rows x heldout_conditions; refuses unless E-OPENROUTER-HELDOUT is in the
                                                                      log, the trial passed, heldout_cap_usd is set and covers the projection, and the
                                                                      key's remaining limit covers it too)
  python -E -X utf8 -m scripts.openrouter_check status               (held-out rows cached per condition)
  python -E -X utf8 -m scripts.openrouter_check analyse              (N1's scoring: boolean answer, no threshold, parse failures and errors count
                                                                      wrong, court-cluster paired bootstrap 10,000 replicates seed 11, per set and pooled;
                                                                      then, SECONDARY, audit check 8's three ways against case type (probability > the dev
                                                                      threshold 0.75, own yes/no, AUROC) on v1 and v2 labels, and the count of rows whose
                                                                      probability equals the claimant rate shown in the CASE TYPE line)
The key comes from OPENROUTER_API_KEY (process environment, else backend/.env) and is never printed or stored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

sys.path.insert(0, ".")
import scripts.frontier_check as fc  # noqa: E402  (registered N1 file, imported unchanged)
import scripts.frontier_heldout as fh  # noqa: E402  (N1 held-out runner, imported unchanged)

ROOT = fc.ROOT
CONFIG = ROOT / "research" / "paper" / "openrouter_check" / "models.yaml"
PREREG = ROOT / "docs" / "paper" / "PREREGISTRATION.md"
MARK_TRIAL = "E-OPENROUTER-TRIAL: "
MARK_HELDOUT = "E-OPENROUTER-HELDOUT: "
OUT = ROOT / "backend" / "data_cache" / "paper1" / "openrouter"
RESULT_MD = ROOT / "docs" / "paper" / "OPENROUTER_RESULT.md"
EXTRA_FIELDS = ("reasoning", "provider", "usage")
SIDE = OUT / "call_log.jsonl"
RESP = OUT / "responses.jsonl"   # every call's full HTTP response body (JSON as returned; account id removed), joined to rows by prompt_sha256
_side_lock = threading.Lock()


def use_folder(d: Path) -> None:
    """N1's cache functions write to fc.CACHE: point them (and the side log) at this check's own folder, never at N1's cache."""
    global SIDE, RESP
    fc.CACHE_DIR, fc.CACHE, SIDE, RESP = d, d / "cache.jsonl", d / "call_log.jsonl", d / "responses.jsonl"


def cfg() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def registered(mark: str) -> bool:
    return PREREG.exists() and mark in PREREG.read_text(encoding="utf-8")


def prompts_sha(system: str, items) -> str:
    return hashlib.sha256("\n".join(c + "|" + r + "|" + hashlib.sha256((system + p).encode()).hexdigest() for c, r, p in items).encode()).hexdigest()


# ---------------------------------------------------------------- request and one call
NO_THINKING = {"none", "minimal", "low"}   # 17 Dec 2026: effort low gave 0 reasoning tokens on google-ai-studio/flex (E-OPENROUTER-REASONING-DIAG)


def reasoning_settings(m: dict) -> dict:
    """A thinking budget (reasoning.max_tokens) when the config sets one, else an effort level; OpenRouter takes one or the other."""
    if m.get("reasoning_max_tokens"):
        return {"max_tokens": int(m["reasoning_max_tokens"]), "exclude": bool(m["reasoning_exclude"])}
    return {"effort": m["reasoning_effort"], "exclude": bool(m["reasoning_exclude"])}


def thinking_refusal(m: dict) -> str | None:
    """The author ruled out a run without thinking (17 Dec 2026): refuse any effort level that gave or may give no reasoning."""
    if m.get("reasoning_max_tokens"):
        if int(m["reasoning_max_tokens"]) < 256 or int(m["reasoning_max_tokens"]) >= int(m["max_tokens"]):
            return f"refusing: reasoning_max_tokens {m['reasoning_max_tokens']} must be at least 256 and below max_tokens {m['max_tokens']}"
        return None
    if str(m.get("reasoning_effort")).lower() in NO_THINKING:
        return f"refusing: reasoning_effort {m.get('reasoning_effort')!r} gives no thinking on this route; the author ruled out a run without thinking (use medium or higher)"
    return None


def request_body(m: dict, system: str, prompt: str, json_mode: bool = True) -> dict:
    body = {"model": m["model_id"], "temperature": m["temperature"], "max_tokens": m["max_tokens"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    body["reasoning"] = reasoning_settings(m)
    body["provider"] = dict(m["provider_routing"])
    if m.get("service_tier"):
        body["service_tier"] = m["service_tier"]
    body["usage"] = {"include": True}
    return body


def save_response(system: str, prompt: str, http: int | None, d, err: str | None) -> None:
    """The full response body of one call (or the error text), with time, HTTP status and the prompt hash; the account id is removed."""
    row = {"prompt_sha256": hashlib.sha256((system + "\n\x00\n" + prompt).encode("utf-8")).hexdigest(), "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "http": http, "error": err, "response": json.loads(scrub(json.dumps(d))) if d is not None else None}
    RESP.parent.mkdir(parents=True, exist_ok=True)
    with _side_lock, RESP.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def side_log(system: str, prompt: str, d: dict | None, err: str | None, body: dict | None = None) -> None:
    """Per call, no prompt or answer text: prompt hash, time, provider that served it, returned model, OpenRouter generation id, finish reasons, full usage
    (billed cost, reasoning tokens) and the request settings actually sent (everything in the body except the messages)."""
    ch = ((d or {}).get("choices") or [{}])[0]
    row = {"prompt_sha256": hashlib.sha256((system + "\n\x00\n" + prompt).encode("utf-8")).hexdigest(), "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "served_by": (d or {}).get("provider"), "returned_model": (d or {}).get("model"), "generation_id": (d or {}).get("id"),
           "finish_reason": ch.get("finish_reason"), "native_finish_reason": ch.get("native_finish_reason"), "usage": (d or {}).get("usage"), "error": err,
           "request_settings": {k: v for k, v in (body or {}).items() if k != "messages"} or None}
    SIDE.parent.mkdir(parents=True, exist_ok=True)
    with _side_lock, SIDE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def call(m: dict, system: str, prompt: str, key: str) -> dict:
    """frontier_check.call_model's loop (same retries, same JSON-mode fallback, same result dict) with the OpenRouter body."""
    json_mode = bool(m.get("json_mode", True))
    headers = {"Content-Type": "application/json", "User-Agent": "paper1-frontier-check/1.0", "Authorization": f"Bearer {key}"}
    t0, err = time.time(), None
    for attempt in range(6):
        body = request_body(m, system, prompt, json_mode)
        try:
            r = requests.post(m["base_url"] + "/chat/completions", headers=headers, json=body, timeout=600)
        except requests.RequestException as e:
            err = f"network:{type(e).__name__}"
            time.sleep(min(60, 2 ** attempt * 3))
            continue
        if r.status_code == 400 and json_mode and "response_format" in r.text:
            json_mode, err = False, "json_mode_rejected_retried_without"
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            err = f"http_{r.status_code}"
            time.sleep(float(r.headers.get("retry-after", 0) or 0) or min(90, 2 ** attempt * 5))
            continue
        if r.status_code != 200:
            side_log(system, prompt, None, f"http_{r.status_code}:{scrub(r.text[:300])}", body)
            save_response(system, prompt, r.status_code, None, f"http_{r.status_code}:{scrub(r.text[:2000])}")
            return {"error": f"http_{r.status_code}:{scrub(r.text[:200])}", "content": None, "returned_model": None, "usage": None,
                    "finish": None, "latency": round(time.time() - t0, 2), "json_mode_used": json_mode}
        d = r.json()
        side_log(system, prompt, d, err, body)
        save_response(system, prompt, 200, d, err)
        ch = (d.get("choices") or [{}])[0]
        return {"error": err, "content": (ch.get("message") or {}).get("content"), "returned_model": d.get("model"), "usage": d.get("usage"),
                "finish": ch.get("finish_reason"), "latency": round(time.time() - t0, 2), "json_mode_used": json_mode}
    side_log(system, prompt, None, f"gave_up_after_retries:{err}", body)
    save_response(system, prompt, None, None, f"gave_up_after_retries:{err}")
    return {"error": f"gave_up_after_retries:{err}", "content": None, "returned_model": None, "usage": None, "finish": None,
            "latency": round(time.time() - t0, 2), "json_mode_used": json_mode}


def scrub(s: str | None) -> str | None:
    """Removes the account id OpenRouter puts in error bodies ("user_id":"user_..."), so stored and exported rows carry no account identifier."""
    import re

    return re.sub(r'"?user_id"?\s*:\s*"[^"]*"', '"user_id":"<removed>"', s) if s else s


def caller(key: str):
    """N1's loops call fc.call_model(..., fake); passing this as `fake` makes them use the OpenRouter call above with the real key."""
    return lambda m, system, prompt: call(m, system, prompt, key)


def key_status() -> dict:
    k = fc.get_key(cfg()["key_env"])
    r = requests.get("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {k}"}, timeout=60)
    d = r.json().get("data", {}) if r.ok else {}
    return {"http": r.status_code, "limit": d.get("limit"), "limit_remaining": d.get("limit_remaining"), "usage": d.get("usage"), "is_free_tier": d.get("is_free_tier")}


# ---------------------------------------------------------------- items and costs
def trial_conditions(m: dict) -> list[str] | None:
    """The author's choice (models.yaml trial_conditions: [A], [B] or [A, B]); None until it is made, and `trial` refuses while it is None."""
    c = m.get("trial_conditions")
    return [str(x) for x in c] if c else None


def trial_items(m: dict, conds: list[str] | None = None):
    system, items = fc.dev_items(int(m["trial_rows"]), int(m["pilot_seed"]))
    keep = set(conds or trial_conditions(m) or fc.CONDITIONS)
    return system, [(c, r, p) for c, r, p in items if c in keep]


def heldout_ids(m: dict) -> set[str] | None:
    """The fixed held-out subset (author's choice 18 Dec 2026), checked against its recorded SHA-256; None means all held-out rows."""
    if not m.get("heldout_subset_file"):
        return None
    p = ROOT / m["heldout_subset_file"]
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != m.get("heldout_subset_sha256"):
        raise SystemExit(f"refusing: {p} SHA-256 {got} is not the recorded {m.get('heldout_subset_sha256')}")
    return {x for x in p.read_text(encoding="utf-8").split("\n") if x}


def heldout_items(m: dict):
    system, items, rows = fh.build_items()
    keep, sub = set(m["heldout_conditions"]), heldout_ids(m)
    if sub is not None:
        rows = [r for r in rows if r["case_id"] in sub]
        assert len(rows) == len(sub), (len(rows), len(sub))
    ids = {r["case_id"] for r in rows}
    return system, [(c, r, p) for c, r, p in items if c in keep and r in ids], rows


def heldout_n(m: dict) -> int:
    sub = heldout_ids(m)
    return len(sub) if sub is not None else fh.EXPECTED_ROWS


def rough_cost(m: dict, system: str, items, out_tokens: int) -> float:
    tin = sum(len(system + p) // 4 for _c, _r, p in items)          # rough: 4 characters per token
    return tin * m["price_in"] / 1e6 + len(items) * out_tokens * m["price_out"] / 1e6


# ---------------------------------------------------------------- trial
def run_trial(m: dict, system: str, items, cache: dict, fake, log=print) -> dict:
    """One row at a time through N1's run_model; stops at the first non-retryable 4xx (for example no endpoint matches the data policy)."""
    done = 0
    for it in items:
        fc.run_model(m, [it], system, cache, fake=fake, log=log)
        row = cache[fc.cache_key(m["provider"], m["model_id"], it[0], it[1], system, it[2])]
        done += 1
        if (row.get("error") or "").startswith("http_4"):
            return {"status": "stopped_on_http_4xx", "calls": done, "error": row["error"][:200]}
    return {"status": "complete", "calls": done}


def feasibility(m: dict, system: str, items) -> dict:
    cache = fc.load_cache()
    rows = [cache.get(fc.cache_key(m["provider"], m["model_id"], c, r, system, p)) for c, r, p in items]
    rows = [r for r in rows if r]
    shas = {r["prompt_sha256"] for r in rows}
    side = [json.loads(x) for x in SIDE.read_text(encoding="utf-8").splitlines() if x.strip()] if SIDE.exists() else []
    last = {}
    for s in side:                                        # the same prompt may have been sent in an earlier attempt (other reasoning
        if s["prompt_sha256"] in shas:                    # settings); only the latest call, whose answer is the cached one, counts
            last[s["prompt_sha256"]] = s
    side = list(last.values())
    n = len(rows)
    strict_fail = sum(r["parsed_strict"] is None for r in rows)
    stop = sum(r["finish"] == "stop" for r in rows)
    versions = sorted({r["returned_model"] for r in rows if r["returned_model"]})
    costs = [float((s.get("usage") or {}).get("cost")) for s in side if (s.get("usage") or {}).get("cost") is not None]
    reasoning = [((s.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") for s in side]
    reasoning = [x for x in reasoning if x is not None]
    tin = [r["tokens_in"] for r in rows if r["tokens_in"]]
    tout = [r["tokens_out"] for r in rows if r["tokens_out"] is not None]
    cost = sum(costs) if costs else sum(tin) * m["price_in"] / 1e6 + sum(tout) * m["price_out"] / 1e6
    per = cost / n if n else 0.0
    ok = {"strict_parse_failure_at_most_10pct": strict_fail <= 0.10 * n, "finish_stop_at_least_90pct": stop >= 0.90 * n,
          "returned_model_on_every_answer": all(r["returned_model"] for r in rows if r["raw"] is not None),
          "every_returned_model_is_the_requested_one": bool(versions) and all(v.startswith(m["returned_model_prefix"]) for v in versions),
          "all_rows_answered": n == len(items)}
    return {"calls": n, "of": len(items), "errors": sum(bool(r["error"]) for r in rows), "strict_parse_failures": strict_fail, "finish_stop": stop,
            "returned_models": versions, "served_by": sorted({s["served_by"] for s in side if s.get("served_by")}),
            "mean_tokens_in": round(sum(tin) / len(tin)) if tin else None, "mean_tokens_out": round(sum(tout) / len(tout)) if tout else None,
            "mean_reasoning_tokens": round(sum(reasoning) / len(reasoning)) if reasoning else None,
            "median_latency_s": sorted(r["latency_s"] for r in rows)[n // 2] if n else None,
            "cost_usd": round(cost, 4), "cost_source": "OpenRouter usage.cost" if costs else "tokens x listed price",
            "heldout_rows": heldout_n(m), "cost_per_call_usd": round(per, 6),
            "projected_heldout_usd_both_conditions_plus_15pct": round(per * 2 * heldout_n(m) * 1.15, 2),
            "projected_heldout_usd_condition_A_only_plus_15pct": round(per * heldout_n(m) * 1.15, 2), "rule": ok, "eligible": all(ok.values())}


# ---------------------------------------------------------------- three ways to score, and the shown-rate count (as audit check 8, 17 Dec 2026)
def answer_of(row: dict | None) -> tuple[bool, bool, float | None]:
    """(has a strict answer, its yes/no, its probability or None). A row with no strict parse has no answer."""
    ps = (row or {}).get("parsed_strict")
    if ps is None:
        return False, False, None
    pr = ps.get("claimant_win_probability")
    return True, bool(ps.get("claimant_prevailed_ai")), (float(pr) if isinstance(pr, (int, float)) and not isinstance(pr, bool) else None)


def three_ways(y, courts, ct_pred, ct_prob, answers: dict, thr: float, reps: int, seed: int) -> dict:
    """Against case type, per condition: (1) probability > thr (the dev C+H2 threshold, heldout_apts_score.dev_fits), (2) the model's own yes/no answer
    (N1's registered rule), (3) AUROC of the probability, no threshold. A row with no answer, or no probability for (1), counts wrong in (1) and (2);
    it gets probability 0.5 in (3). Court-cluster paired bootstrap: the same draws for the model and case type."""
    import numpy as np
    import scripts.paper1_d6 as d6
    from scripts.paper1_bundle_posthoc import Boot, ci, mcc1

    y, ctb, ctp = np.asarray(y, bool), np.asarray(ct_pred, bool), np.asarray(ct_prob, float)
    bt = Boot(list(courts), reps=reps, seed=seed)
    b0 = bt.mcc(y, ctb)
    a0 = d6.boot_auc(y, ctp, list(courts), reps=reps, seed=seed)
    auc0 = float(d6.auc_weighted(y, ctp, np.ones(len(y))))
    out = {"n": int(len(y)), "clusters": len(set(courts)), "claimant_rate": float(y.mean()), "threshold": float(thr), "case_type_mcc": mcc1(y, ctb), "case_type_auroc": auc0}
    for c, ans in answers.items():
        has = np.array([a[0] for a in ans], bool)
        yes = np.array([a[1] for a in ans], bool)
        hasp = np.array([a[2] is not None for a in ans], bool)
        prob = np.array([a[2] if a[2] is not None else 0.5 for a in ans], float)
        p_thr = np.where(hasp, prob > thr, ~y)
        p_yes = np.where(has, yes, ~y)
        e = {"no_answer": int((~has).sum()), "answer_without_probability": int((has & ~hasp).sum())}
        for way, pred in (("probability_above_threshold", p_thr), ("own_answer", p_yes)):
            d = bt.mcc(y, pred) - b0
            e[way] = {"mcc": mcc1(y, pred), "minus_case_type": mcc1(y, pred) - mcc1(y, ctb), "ci95": ci(d), "beats_case_type": bool(ci(d)[0] > 0)}
        a1 = d6.boot_auc(y, prob, list(courts), reps=reps, seed=seed)
        auc1 = float(d6.auc_weighted(y, prob, np.ones(len(y))))
        da = a1 - a0
        da = da[np.isfinite(da)]           # a court resample holding only one class has no AUROC (happens on the 20-row trial, not on 1,966 rows); those draws are dropped and counted
        e["auroc"] = {"auroc": auc1, "minus_case_type": auc1 - auc0, "ci95": ci(da), "beats_case_type": bool(ci(da)[0] > 0), "bootstrap_draws_used": int(len(da)), "of": int(reps)}
        e["yes_with_probability_at_or_below_threshold"] = int(sum(1 for a in ans if a[0] and a[1] and a[2] is not None and a[2] <= thr))
        e["no_with_probability_above_threshold"] = int(sum(1 for a in ans if a[0] and not a[1] and a[2] is not None and a[2] > thr))
        out[c] = e
    return out


def shown_rate_matches(answers: dict, shown: list[float]) -> dict:
    """Rows whose probability equals the claimant rate the CASE TYPE line shows (rounded to a whole percent, as paper1_bundle.type_line prints it).
    Condition B never shows the line: its count is chance agreement with the same per-row figure (the control)."""
    out = {}
    for c, ans in answers.items():
        withp = [(a, s) for a, s in zip(ans, shown) if a[2] is not None]
        hit = [(a, s) for a, s in withp if abs(a[2] - s) < 1e-9]
        out[c] = {"with_probability": len(withp), "equals_shown_rate": len(hit), "share": (len(hit) / len(withp)) if withp else None,
                  "of_which_yes": sum(1 for a, _s in hit if a[1]), "line_shown": c == "A"}
    return out


def ways_md(title: str, b: dict, conds) -> list[str]:
    f3 = lambda x: f"{x:+.3f}"  # noqa: E731
    cell = lambda e: f"{f3(e['minus_case_type'])} ({f3(e['ci95'][0])} to {f3(e['ci95'][1])})"  # noqa: E731
    L = [f"### {title}: n {b['n']}, {b['clusters']} courts, claimant {100 * b['claimant_rate']:.1f}%, case type MCC {f3(b['case_type_mcc'])}, AUROC {b['case_type_auroc']:.3f}", "",
         f"| condition | p > {b['threshold']:.2f}: MCC; minus case type (95% CI) | own yes/no: MCC; minus case type (95% CI) | AUROC; minus case type (95% CI) | no answer |", "|---|---|---|---|---|"]
    for c in conds:
        e = b[c]
        L.append(f"| {c} | {f3(e['probability_above_threshold']['mcc'])}; {cell(e['probability_above_threshold'])} | {f3(e['own_answer']['mcc'])}; {cell(e['own_answer'])} | "
                 f"{e['auroc']['auroc']:.3f}; {cell(e['auroc'])} | {e['no_answer']} |")
    return L + [""]


def rate_md(r: dict) -> list[str]:
    L = ["| condition | line shown | answers with a probability | probability = shown rate | of which yes |", "|---|---|---|---|---|"]
    for c, e in r.items():
        L.append(f"| {c} | {'yes' if e['line_shown'] else 'no (control)'} | {e['with_probability']} | {e['equals_shown_rate']}" + (f" ({100 * e['share']:.1f}%)" if e["share"] is not None else "") + f" | {e['of_which_yes']} |")
    return L + [""]


def dev_context(ids: list[str]) -> dict:
    """Dev rows: v1 label, court, category, the out-of-fold prior shown in prompt A (paper1_bundle.load_subset_cases, as frontier_check.dev_items),
    and the canonical case type (heldout_apts_score.dev_fits, fit on ALL dev contested rows, so in-sample on these rows)."""
    import numpy as np
    import scripts.paper1_bundle as pb
    import scripts.paper1_review_fixes as rf
    from scripts.heldout_apts_score import dev_fits

    v, _ = rf.load_view("v1")
    con = {r["case_id"]: r for r in v if r["ending"] in rf.an.CONTESTED}
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "ids.json"
        f.write_text(json.dumps(ids), encoding="utf-8")
        run, _ext, pri = pb.load_subset_cases(str(f))
    court = {c["case_id"]: (c.get("source") or {}).get("court") or con[c["case_id"]].get("court") or "?" for c in run}
    enc, ctm, thr, _ = dev_fits()
    X = enc.transform(np.array([[str(con[i].get("category"))] for i in ids]))
    return {"y": [bool(con[i]["y"]) for i in ids], "courts": [court[i] for i in ids], "category": [str(con[i].get("category")) for i in ids],
            "ct_pred": ctm.predict(X).astype(bool), "ct_prob": ctm.predict_proba(X)[:, 1],
            "shown": [round(100 * pri[i]["claimant_rate"]) / 100 for i in ids], "thr": thr}


def v2_labels(ids: list[str]) -> dict:
    """tag_rule_v2 on the held-out raw text: decreed or ex parte decreed -> True, dismissed -> False, anything else -> None (row left out)."""
    from scripts.tag_rule_v2 import classify_disposal_v2

    want, out = set(ids), {}
    for d in ("heldout_apts", "heldout_apts2"):
        for ln in (ROOT / "backend" / "data_cache" / "paper1" / d / "texts.jsonl").open(encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                if r["case_id"] in want:
                    t = classify_disposal_v2(r["text"])
                    out[r["case_id"]] = True if t in ("decreed", "ex_parte_decreed") else False if t == "dismissed" else None
    return out


def dev_meta(ids: list[str], ctx: dict) -> dict:
    return {i: {"set": "dev", "court": ctx["courts"][k], "category": ctx["category"][k], "shown_claimant_rate": ctx["shown"][k], "label_v1": ctx["y"][k], "label_v2": None,
                "case_type_pred": bool(ctx["ct_pred"][k]), "case_type_prob": float(ctx["ct_prob"][k])} for k, i in enumerate(ids)}


def trial_scoring(m: dict, system: str, items, ctx: dict | None = None) -> dict | None:
    """The trial's 20 dev rows scored the three ways against case type, per condition run; descriptive only, no rule depends on it."""
    cache = fc.load_cache()
    conds = sorted({c for c, _r, _p in items})
    ids = sorted({r for _c, r, _p in items})
    got = {(c, r): cache.get(fc.cache_key(m["provider"], m["model_id"], c, r, system, p)) for c, r, p in items}
    conds = [c for c in conds if all(got.get((c, i)) for i in ids)]
    if not conds:
        return None
    ctx = ctx or dev_context(ids)
    answers = {c: [answer_of(got[(c, i)]) for i in ids] for c in conds}
    return {"rows": len(ids), "conditions": conds, "labels": "v1 (dev)", "case_type_note": "canonical case type fit on all dev contested rows: in-sample on these rows",
            "three_ways": three_ways(ctx["y"], ctx["courts"], ctx["ct_pred"], ctx["ct_prob"], answers, ctx["thr"], fh.REPS, fh.SEED),
            "shown_rate": shown_rate_matches(answers, ctx["shown"])}


# ---------------------------------------------------------------- benchmark export (every stored field, one file per stage)
BENCH_FIELDS = ["stage", "row_id", "condition", "set", "court", "category", "shown_claimant_rate", "label_v1", "label_v2", "case_type_pred", "case_type_prob",
                "in_heldout_half", "prompt_sha256", "row_status", "answered_strict", "answer_claimant_prevails", "claimant_win_probability", "reason", "lenient_claimant_prevails",
                "lenient_probability", "finish", "native_finish_reason", "cut_off", "returned_model", "served_by", "route_requested", "service_tier_requested",
                "reasoning_requested", "max_tokens_requested", "generation_id", "tokens_in", "tokens_out", "reasoning_tokens", "cost_usd", "latency_s",
                "json_mode_used", "ts", "error", "raw_answer", "raw_response_in"]


def git_state() -> dict:
    import subprocess

    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:  # noqa: BLE001
            return None
    return {"commit": run("rev-parse", "HEAD"), "branch": run("branch", "--show-current"),
            "runner_or_config_uncommitted": bool(run("status", "--porcelain", "--", "backend/scripts/openrouter_check.py", "research/paper/openrouter_check/models.yaml"))}


def export_benchmark(m: dict, system: str, items, meta: dict, stage: str, out_dir: Path, extra: dict | None = None) -> dict:
    """Writes out_dir/: rows.csv (one line per call: inputs' metadata, labels, case type, the answer, usage and cost, the raw answer text),
    prompts.jsonl (every prompt sent, by hash), manifest.json (model, request settings, code commit, prompt hashes, label and baseline definitions,
    totals, and the sha256 of each file). meta: row_id -> {set, court, category, shown_claimant_rate, label_v1, label_v2, case_type_pred, case_type_prob}.
    Rows with no stored answer are written with empty answer fields; nothing is dropped."""
    import csv

    cache = fc.load_cache()
    side = {}
    if SIDE.exists():
        for x in SIDE.read_text(encoding="utf-8").splitlines():
            if x.strip():
                s = json.loads(x)
                side[s["prompt_sha256"]] = s                      # the last call logged for a prompt is the one whose answer is cached
    resp = {}
    if RESP.exists():
        for x in RESP.read_text(encoding="utf-8").splitlines():
            if x.strip():
                z = json.loads(x)
                resp[z["prompt_sha256"]] = z                      # latest full response per prompt, as for the side log
    half = heldout_ids(m)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, n_ans, cost, tin, tout, n_resp = [], 0, 0.0, 0, 0, 0
    for c, rid, p in items:
        r = cache.get(fc.cache_key(m["provider"], m["model_id"], c, rid, system, p)) or {}
        sha = hashlib.sha256((system + "\n\x00\n" + p).encode("utf-8")).hexdigest()
        s = side.get(sha) or {}
        u = s.get("usage") or {}
        ps, pl = r.get("parsed_strict"), r.get("parsed_lenient")
        rs = s.get("request_settings") or {}
        cut = (r.get("finish") == "length") or (str(s.get("native_finish_reason") or "").upper() == "MAX_TOKENS")
        row = {"stage": stage, "row_id": rid, "condition": c, **{k: meta.get(rid, {}).get(k) for k in ("set", "court", "category", "shown_claimant_rate", "label_v1", "label_v2", "case_type_pred", "case_type_prob")},
               "in_heldout_half": (rid in half) if (half is not None and stage == "heldout") else None,
               "prompt_sha256": sha,
               "row_status": ("answered" if ps is not None else "cut_off" if cut else "no_strict_answer") if r else
                             ("set_aside_no_model_reply" if sha in resp else "not_called"),
               "answered_strict": ps is not None, "answer_claimant_prevails": (ps or {}).get("claimant_prevailed_ai"),
               "claimant_win_probability": (ps or {}).get("claimant_win_probability"), "reason": (ps or pl or {}).get("reason"),
               "lenient_claimant_prevails": (pl or {}).get("claimant_prevailed_ai"), "lenient_probability": (pl or {}).get("claimant_win_probability"),
               "finish": r.get("finish"), "native_finish_reason": s.get("native_finish_reason"), "cut_off": cut if r else None,
               "returned_model": r.get("returned_model"), "served_by": s.get("served_by"),
               "route_requested": ",".join((rs.get("provider") or {}).get("only") or []) or None, "service_tier_requested": rs.get("service_tier"),
               "reasoning_requested": json.dumps(rs.get("reasoning"), sort_keys=True) if rs.get("reasoning") else None, "max_tokens_requested": rs.get("max_tokens"),
               "generation_id": s.get("generation_id"), "tokens_in": r.get("tokens_in"), "tokens_out": r.get("tokens_out"),
               "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), "cost_usd": u.get("cost"), "latency_s": r.get("latency_s"),
               "json_mode_used": r.get("json_mode_used"), "ts": r.get("ts"), "error": scrub(r.get("error")), "raw_answer": r.get("raw"),
               "raw_response_in": "responses.jsonl" if sha in resp else None}
        rows.append(row)
        n_resp += sha in resp
        n_ans += ps is not None
        cost += float(u.get("cost") or 0)
        tin += int(r.get("tokens_in") or 0)
        tout += int(r.get("tokens_out") or 0)
    with (out_dir / "rows.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BENCH_FIELDS)
        w.writeheader()
        w.writerows(rows)
    with (out_dir / "prompts.jsonl").open("w", encoding="utf-8") as f:
        for c, rid, p in items:
            f.write(json.dumps({"condition": c, "row_id": rid, "prompt_sha256": hashlib.sha256((system + "\n\x00\n" + p).encode("utf-8")).hexdigest(), "user_prompt": p}, ensure_ascii=False) + "\n")
    with (out_dir / "responses.jsonl").open("w", encoding="utf-8") as f:   # the full response body behind each row (latest call per prompt)
        for c, rid, p in items:
            sha = hashlib.sha256((system + "\n\x00\n" + p).encode("utf-8")).hexdigest()
            if sha in resp:
                f.write(json.dumps({"condition": c, "row_id": rid, **resp[sha]}, ensure_ascii=False) + "\n")
    files = {n: hashlib.sha256((out_dir / n).read_bytes()).hexdigest() for n in ("rows.csv", "prompts.jsonl", "responses.jsonl")}
    man = {"stage": stage, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model_id": m["model_id"], "provider": m["provider"],
           "request_settings": {"temperature": m["temperature"], "max_tokens": m["max_tokens"], "json_mode": m.get("json_mode", True), "reasoning": reasoning_settings(m),
                                "reasoning_exclude": m["reasoning_exclude"], "provider_routing": m["provider_routing"]},
           "system_prompt": system, "system_prompt_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(), "prompts_sha": prompts_sha(system, items),
           "conditions": sorted({c for c, _r, _p in items}), "calls": len(items), "calls_with_a_cached_answer": sum(1 for x in rows if x["ts"]),
           "calls_with_full_response_saved": n_resp, "answered_strict": n_ans, "billed_cost_usd": round(cost, 6), "tokens_in": tin, "tokens_out": tout,
           "code": git_state(), "registration": {"trial": registered(MARK_TRIAL), "heldout": registered(MARK_HELDOUT)},
           "definitions": {"condition_A": "prompt with the CASE TYPE line (category and the claimant rate of that category in the dev reference set)",
                           "condition_B": "the same prompt without that line", "label_v1": "frozen ending-tag rule v1 (claimant prevailed = decreed)",
                           "label_v2": "tag_rule_v2 (operative paragraph); empty where v2 gives neither decreed nor dismissed, or not computed",
                           "case_type": "canonical case-type logistic regression fit on the dev contested rows (heldout_apts_score.dev_fits); category = dev categoriser's prediction (held-out) or the dev category (dev rows)",
                           "shown_claimant_rate": "the rate printed in condition A's CASE TYPE line, rounded to a whole percent",
                           "answered_strict": "the answer parsed as strict JSON with a boolean and a probability in [0, 1] (frontier_check.accept)",
                           "row_status": "answered | cut_off | no_strict_answer (scored: the last two count wrong) | set_aside_no_model_reply (refused, no credit, network or server failure; rerun, not scored) | not_called",
                           "cut_off": "the reply stopped at the output cap (finish 'length' or Google's MAX_TOKENS); such a reply counts wrong in the primary",
                           "in_heldout_half": "true for rows in the fixed random 983-row half (heldout_subset); empty for development rows",
                           "raw_response_in": "file holding the full HTTP response body for the row's latest call, joined on prompt_sha256"},
           "heldout_subset": ({"file": m.get("heldout_subset_file"), "sha256": m.get("heldout_subset_sha256"), "rows": len(half), "seed": 20261218,
                               "method": "random.Random(20261218).sample(sorted(ids), 983) over the 1,966 fully contested H1+H2 ids; ids only (scripts/openrouter_half.py draw)",
                               "column": "in_heldout_half"} if (half is not None and stage == "heldout") else None),
           "files_sha256": files,
           "visibility": "PRIVATE: not to be published or shared until the paper is accepted (author's instruction, 18 Dec 2026); kept under backend/data_cache/, which is git-ignored",
           "privacy": "no API key, no account id (scrubbed from errors and responses); prompts hold judgment extracts from the public eCourts mirror",
           **(extra or {})}
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return man


def heldout_meta(rows: list[dict]) -> dict:
    """Per held-out row: set, court, category, shown rate, labels v1 and v2, canonical case type (no model call)."""
    import numpy as np
    from scripts.heldout_apts_score import dev_fits

    enc, ctm, _thr, _ = dev_fits()
    X = enc.transform(np.array([[str(r["cat"])] for r in rows]))
    pred, prob = ctm.predict(X).astype(bool), ctm.predict_proba(X)[:, 1]
    v2 = v2_labels([r["case_id"] for r in rows])
    return {r["case_id"]: {"set": r["set"], "court": r["court"], "category": r["cat"], "shown_claimant_rate": round(100 * r["prior"]["claimant_rate"]) / 100,
                           "label_v1": bool(r["y"]), "label_v2": v2.get(r["case_id"]), "case_type_pred": bool(pred[k]), "case_type_prob": float(prob[k])}
            for k, r in enumerate(rows)}


def export_heldout(m: dict) -> dict:
    """The held-out benchmark folder for whatever is cached now (complete or not); rows not yet answered are written with empty answer fields."""
    system, items, rows = heldout_items(m)
    man = export_benchmark(m, system, items, heldout_meta(rows), "heldout", fc.CACHE_DIR / "benchmark_heldout")
    print(f"benchmark files: {fc.CACHE_DIR / 'benchmark_heldout'} ({man['calls_with_a_cached_answer']} of {man['calls']} calls cached, "
          f"{man['calls_with_full_response_saved']} full responses, billed USD {man['billed_cost_usd']})", flush=True)
    return man


def cmd_export(_a) -> int:
    export_heldout(cfg())
    return 0


# ---------------------------------------------------------------- held-out scoring (N1's frontier_heldout.cmd_analyse, applied to this model)
def analyse(m: dict, md_path: Path) -> dict | None:
    import numpy as np
    import scripts.h2_run_score as h2
    from scripts.paper1_bundle_posthoc import Boot, ci, mcc1
    from scripts.paper_v3_analyses import diff_stats

    system, items, rows = heldout_items(m)
    conds = list(m["heldout_conditions"])
    cache = fc.load_cache()
    got = {(c, r): cache.get(fc.cache_key(m["provider"], m["model_id"], c, r, system, p)) for c, r, p in items}
    counts = {c: sum(1 for (cc, _r), v in got.items() if cc == c and v is not None) for c in conds}
    n_rows = len(rows)
    if any(counts[c] != n_rows for c in conds):
        print(f"STOP: incomplete, rows cached per condition {counts} of {n_rows}; not scored")
        return None
    hs, _L, _nx, _pc, _r = h2.rows_for(h2.DIR2, False)
    enc, ctm, _thr, _ = hs.dev_fits()
    ids = [r["case_id"] for r in rows]
    y = np.array([r["y"] for r in rows])
    courts = [r["court"] for r in rows]
    ctb = np.array([bool(ctm.predict(enc.transform(np.array([[r["cat"]]])))[0]) for r in rows])
    preds, valid = {}, {}
    for c in conds:
        p, v = [], []
        for rid, yy in zip(ids, y):
            row = got[(c, rid)]
            ok = row["parsed_strict"] is not None
            v.append(ok)
            p.append(bool(row["parsed_strict"]["claimant_prevailed_ai"]) if ok else (not bool(yy)))   # no valid answer counts wrong
        preds[c], valid[c] = np.array(p), np.array(v)

    def block(sel):
        yy, cc, bb = y[sel], [courts[i] for i in np.where(sel)[0]], ctb[sel]
        bt = Boot(cc, reps=fh.REPS, seed=fh.SEED)
        mb = bt.mcc(yy, bb)
        o, boots = {"n": int(sel.sum()), "clusters": len(set(cc)), "baseline_mcc": mcc1(yy, bb)}, {}
        for c in conds:
            pc = preds[c][sel]
            boots[c] = bt.mcc(yy, pc)
            o[c] = {"mcc": mcc1(yy, pc), "mcc_ci95": ci(boots[c]), "minus_baseline": diff_stats(boots[c] - mb, mcc1(yy, pc) - mcc1(yy, bb)),
                    "agreement_with_baseline": float(np.mean(pc == bb)), "beats_case_type": bool(ci(boots[c] - mb)[0] > 0)}
        if "A" in conds and "B" in conds:
            o["A_minus_B"] = {"diff": o["A"]["mcc"] - o["B"]["mcc"], "ci95": ci(boots["A"] - boots["B"])}
        return o

    sets = {"pooled": np.ones(len(y), dtype=bool)}
    for s in sorted({r["set"] for r in rows}):
        sets[s] = np.array([r["set"] == s for r in rows])
    res = {"model": m["model_id"], "conditions": conds, "rows": n_rows, "heldout_subset_sha256": m.get("heldout_subset_sha256"), "reps": fh.REPS, "seed": fh.SEED,
           "returned_models": sorted({r["returned_model"] for r in got.values() if r["returned_model"]}),
           "primary_parse_failures_as_wrong": {k: block(v) for k, v in sets.items()},
           "parse_failures": {c: int((~valid[c]).sum()) for c in conds},
           "errors": {c: int(sum(1 for rid in ids if got[(c, rid)]["error"] and got[(c, rid)].get("raw") is None)) for c in conds},
           "finish_not_stop": {c: int(sum(1 for rid in ids if got[(c, rid)]["finish"] != "stop")) for c in conds},
           "exploratory_rows_recoverable_by_lenient_parse": {c: int(sum(1 for rid in ids if got[(c, rid)]["parsed_strict"] is None and got[(c, rid)]["parsed_lenient"] is not None)) for c in conds}}
    res["excluding_parse_failures"] = block(np.logical_and.reduce([valid[c] for c in conds]))
    # SECONDARY (added 17 Dec 2026, before any call; the primary above is unchanged): the three ways of audit check 8, v1 and v2 labels, and the shown-rate count
    _e, _c, thr, _ = hs.dev_fits()
    ctp = ctm.predict_proba(enc.transform(np.array([[r["cat"]] for r in rows])))[:, 1]
    answers = {c: [answer_of(got[(c, rid)]) for rid in ids] for c in conds}
    v2 = v2_labels(ids)
    keep = [k for k, rid in enumerate(ids) if v2.get(rid) is not None]
    res["three_ways"] = {"v1": three_ways(y, courts, ctb, ctp, answers, thr, fh.REPS, fh.SEED),
                         "v2": three_ways([v2[ids[k]] for k in keep], [courts[k] for k in keep], ctb[keep], ctp[keep], {c: [a[k] for k in keep] for c, a in answers.items()}, thr, fh.REPS, fh.SEED)}
    res["shown_rate"] = shown_rate_matches(answers, [round(100 * r["prior"]["claimant_rate"]) / 100 for r in rows])
    meta = {r["case_id"]: {"set": r["set"], "court": r["court"], "category": r["cat"], "shown_claimant_rate": round(100 * r["prior"]["claimant_rate"]) / 100,
                           "label_v1": bool(r["y"]), "label_v2": v2.get(r["case_id"]), "case_type_pred": bool(ctb[k]), "case_type_prob": float(ctp[k])} for k, r in enumerate(rows)}
    man = export_benchmark(m, system, items, meta, "heldout", fc.CACHE_DIR / "benchmark_heldout",
                           {"threshold_dev": float(thr), "analysis_file": "openrouter_analysis.json", "result_md": str(md_path)})
    res["benchmark"] = {"dir": str(fc.CACHE_DIR / "benchmark_heldout"), "files_sha256": man["files_sha256"], "billed_cost_usd": man["billed_cost_usd"]}
    md_path.parent.mkdir(parents=True, exist_ok=True)
    (fc.CACHE_DIR / "openrouter_analysis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    with (fc.CACHE_DIR / "openrouter_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("row_id,set,court,label,case_type_baseline," + ",".join(f"{c}_answer,{c}_valid" for c in conds) + "\n")
        for i, rid in enumerate(ids):
            f.write(f"{rid},{rows[i]['set']},{courts[i]},{int(y[i])},{int(ctb[i])}," + ",".join(f"{int(preds[c][i])},{int(valid[c][i])}" for c in conds) + "\n")
    f3 = lambda x: f"{x:+.3f}"  # noqa: E731
    L = [f"# Closed frontier model, held-out result ({m['model_id']} via OpenRouter; registration E-OPENROUTER-HELDOUT)", "",
         f"Rows {n_rows} per condition (fixed random half, id file sha256 {str(m.get('heldout_subset_sha256'))[:12]}); conditions {conds}. MCC of the boolean answer, no threshold tuning; parse failures and errors count as wrong; "
         f"court-cluster paired bootstrap, {fh.REPS} replicates, seed {fh.SEED}. Temperature sent as 0 (documented as ignored on this model); reasoning "
         f"{reasoning_settings(m)}. Returned models: {res['returned_models']}.", ""]
    for s, b in res["primary_parse_failures_as_wrong"].items():
        L += [f"## Primary (parse failures counted wrong), {s}: n {b['n']}, {b['clusters']} courts, case type {f3(b['baseline_mcc'])}", ""]
        for c in conds:
            e, d = b[c], b[c]["minus_baseline"]
            L.append(f"* Condition {c}: MCC {f3(e['mcc'])} ({f3(e['mcc_ci95'][0])} to {f3(e['mcc_ci95'][1])}); minus case type {f3(d['diff'])} "
                     f"({f3(d['ci95'][0])} to {f3(d['ci95'][1])}); agreement with case type {100 * e['agreement_with_baseline']:.1f}%; "
                     f"beats case type (lower 95% limit above 0): {e['beats_case_type']}.")
        if "A_minus_B" in b:
            L.append(f"* A minus B {f3(b['A_minus_B']['diff'])} ({f3(b['A_minus_B']['ci95'][0])} to {f3(b['A_minus_B']['ci95'][1])}).")
        L.append("")
    e = res["excluding_parse_failures"]
    L += [f"## Excluding rows with any parse failure: n {e['n']}, case type {f3(e['baseline_mcc'])}", ""]
    L += [f"* Condition {c}: MCC {f3(e[c]['mcc'])}; minus case type {f3(e[c]['minus_baseline']['diff'])} "
          f"({f3(e[c]['minus_baseline']['ci95'][0])} to {f3(e[c]['minus_baseline']['ci95'][1])})." for c in conds]
    L += ["", f"Strict parse failures {res['parse_failures']}; errors {res['errors']}; finish not stop {res['finish_not_stop']}; "
              f"recoverable by a lenient parse (exploratory, not used) {res['exploratory_rows_recoverable_by_lenient_parse']}.", "",
          "## Secondary: three ways to score against case type (as audit check 8; not the registered primary)", "",
          f"(1) probability > {thr:.2f}, the dev C+H2 threshold registered for Sarvam; (2) the model's own yes/no answer (the primary's rule); (3) AUROC of the probability. "
          "A row with no answer (or no probability, for 1) counts wrong in (1) and (2) and gets probability 0.5 in (3). Court-cluster paired bootstrap, "
          f"{fh.REPS} replicates, seed {fh.SEED}. v2 labels: tag_rule_v2 on the raw text; rows it does not tag decreed or dismissed are left out.", ""]
    L += ways_md("v1 labels", res["three_ways"]["v1"], conds) + ways_md("v2 labels", res["three_ways"]["v2"], conds)
    L += ["## Probability equal to the claimant rate shown in the CASE TYPE line", ""] + rate_md(res["shown_rate"])
    md_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return res


# ---------------------------------------------------------------- commands
def cmd_plan(_a) -> int:
    m = cfg()
    print(f"model {m['model_id']}; reasoning {reasoning_settings(m)}; routing {m['provider_routing']}")
    print(f"trial conditions chosen: {trial_conditions(m) or 'NOT YET (the author chooses; trial refuses until then)'}; registered: {registered(MARK_TRIAL)}")
    for conds in (["A"], ["B"], ["A", "B"]):
        system, items = trial_items(m, conds)
        print(f"  trial option {'+'.join(conds)}: {len(items)} requests, prompts sha {prompts_sha(system, items)[:12]}; rough cost USD "
              f"{rough_cost(m, system, items, 300):.2f}-{rough_cost(m, system, items, 900):.2f}, worst case {rough_cost(m, system, items, int(m['max_tokens'])):.2f} "
              f"(cap {m['trial_cap_usd']})")
    hsys, hitems, _rows = heldout_items(m)
    print(f"held-out: {len(hitems)} requests, conditions {m['heldout_conditions']}, prompts sha {prompts_sha(hsys, hitems)[:12]}; rough cost USD "
          f"{rough_cost(m, hsys, hitems, 300):.0f}-{rough_cost(m, hsys, hitems, 900):.0f} (+15%: {1.15 * rough_cost(m, hsys, hitems, 300):.0f}-"
          f"{1.15 * rough_cost(m, hsys, hitems, 900):.0f}); cap {m['heldout_cap_usd']}; registered: {registered(MARK_HELDOUT)}")
    return 0


def cmd_dry(_a) -> int:
    m = cfg()
    m["rpm"] = None                                        # no waiting on fake answers
    system, items = trial_items(m)
    # 1. The request body is N1's plus exactly the three OpenRouter fields.
    captured = []

    class R:
        status_code, headers, text = 200, {}, ""

        def __init__(self, d):
            self._d = d

        def json(self):
            return self._d

    fake_answer = {"model": "google/gemini-4-carbon-fake", "provider": "Google",
                   "choices": [{"message": {"content": json.dumps({"claimant_prevails": True, "claimant_win_probability": 0.7, "reason": "x"})}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 2000, "completion_tokens": 300, "total_tokens": 2300, "cost": 0.007, "completion_tokens_details": {"reasoning_tokens": 250}}}
    real_post = requests.post
    try:
        requests.post = lambda url, **kw: (captured.append((url, kw)), R(fake_answer))[1]
        _c, _r, p = items[0]
        fc.call_model(m, system, p, "K")                                       # N1's own call: what N1 sent
        with tempfile.TemporaryDirectory() as td:
            use_folder(Path(td))
            res = call(m, system, p, "K")                                      # this check's call
            side = [json.loads(x) for x in SIDE.read_text(encoding="utf-8").splitlines()]
    finally:
        requests.post = real_post
    n1_body, ours = captured[0][1]["json"], captured[1][1]["json"]
    assert {k: v for k, v in ours.items() if k not in EXTRA_FIELDS} == n1_body, "request differs from N1's beyond the three OpenRouter fields"
    assert set(ours) - set(n1_body) == set(EXTRA_FIELDS) and captured[1][0] == "https://openrouter.ai/api/v1/chat/completions"
    assert ours["provider"] == {"data_collection": "deny", "zdr": True, "allow_fallbacks": False} and ours["reasoning"]["effort"] == "low"
    assert res["content"] and res["returned_model"] == "google/gemini-4-carbon-fake" and side[0]["usage"]["cost"] == 0.007 and "content" not in json.dumps(side)
    print("dry 1: request = N1's body + reasoning, provider, usage; side log holds no text: ok")
    # 2. Trial flow on fake answers (N1's fake responder), in a temporary folder.
    with tempfile.TemporaryDirectory() as td:
        use_folder(Path(td))
        cache: dict = {}
        r1 = run_trial(m, system, items, cache, fc.fake_responder, log=lambda s: None)
        n1 = len(cache)
        run_trial(m, system, items, cache, fc.fake_responder, log=lambda s: None)
        assert r1["status"] == "complete" and n1 == len(cache) == len(items), "a cached trial row was called again"
        fz = feasibility(dict(m, returned_model_prefix=m["model_id"]), system, items)
        assert fz["calls"] == len(items) and fz["cost_source"] == "tokens x listed price"
        print(f"dry 2: trial flow ok ({len(items)} fake rows, conditions {sorted({c for c, _r, _p in items})}, no repeat call); feasibility fields: {sorted(fz)}")
        sc = trial_scoring(m, system, items)
        assert sc is not None and sc["conditions"] == ["A", "B"] and sc["rows"] == int(m["trial_rows"])
        for c in ("A", "B"):
            e = sc["three_ways"][c]
            assert all(w in e for w in ("probability_above_threshold", "own_answer", "auroc")) and e["no_answer"] > 0   # the fake responder's 'bad' answers
        assert sc["shown_rate"]["A"]["equals_shown_rate"] == 0                          # fake probability 0.6 is never a shown rate
        print(f"dry 2b: trial scoring ok on fake answers (three ways x {sc['conditions']}, shown-rate count; threshold {sc['three_ways']['threshold']:.2f})")
        # stop on a non-retryable 4xx
        cache2: dict = {}
        use_folder(Path(td) / "b")
        r2 = run_trial(m, system, items, cache2, lambda *_: {"error": "http_404:No endpoints found matching your data policy", "content": None, "returned_model": None,
                                                              "usage": None, "finish": None, "latency": 0.1, "json_mode_used": True}, log=lambda s: None)
        assert r2["status"] == "stopped_on_http_4xx" and r2["calls"] == 1, r2
        print("dry 3: trial stops after the first 4xx (one call): ok")
    # 3. Held-out flow and N1's scoring on fake answers.
    hsys, hitems, _rows = heldout_items(m)
    with tempfile.TemporaryDirectory() as td:
        use_folder(Path(td))
        cache = {}
        q = lambda s: None  # noqa: E731
        r = fh.run_until_done(m, hitems, hsys, cache, 8, fake=fc.fake_responder, log=q)
        n1 = len(cache)
        fh.run_until_done(m, hitems, hsys, cache, 8, fake=fc.fake_responder, log=q)
        assert r["status"] == "complete" and n1 == len(cache) == len(hitems), (r, n1, len(cache))
        out = analyse(m, Path(td) / "RESULT_dry.md")
        assert out is not None and round(out["primary_parse_failures_as_wrong"]["pooled"]["baseline_mcc"], 3) == 0.400, "case-type baseline differs from N1's"
        tw = out["three_ways"]
        assert (round(tw["v1"]["case_type_mcc"], 3), round(tw["v1"]["case_type_auroc"], 3), tw["v1"]["n"]) == (0.400, 0.757, 1966), "v1 case type differs from audit check 8"
        assert (round(tw["v2"]["case_type_mcc"], 3), round(tw["v2"]["case_type_auroc"], 3), tw["v2"]["n"]) == (0.437, 0.767, 1965), "v2 case type differs from audit check 8"
        for c in m["heldout_conditions"]:
            assert abs(tw["v1"][c]["own_answer"]["mcc"] - out["primary_parse_failures_as_wrong"]["pooled"][c]["mcc"]) < 1e-12, "own-answer MCC differs from the primary"
        print(f"dry 4: held-out flow ok ({len(hitems)} fake rows, resumable); scoring reproduces case-type MCC 0.400; three ways reproduce check 8's case type "
              "(v1 0.400 / 0.757, v2 0.437 / 0.767) and the own-answer MCC equals the primary; fake answers only, nothing sent")
    use_folder(OUT)
    return 0


def cmd_key(_a) -> int:
    print(json.dumps(key_status()))
    return 0


def cmd_trial(a) -> int:
    m = cfg()
    if not a.go:
        print("refusing: pass --go")
        return 2
    if not registered(MARK_TRIAL):
        print(f"refusing: no '{MARK_TRIAL}' entry in {PREREG}")
        return 2
    if not trial_conditions(m):
        print("refusing: trial_conditions is not set in models.yaml ([A], [B] or [A, B]; the author chooses)")
        return 2
    if thinking_refusal(m):
        print(thinking_refusal(m))
        return 2
    use_folder(OUT)
    if fc.CACHE.exists() and fc.CACHE.read_text(encoding="utf-8").strip():
        print("refusing: the cache already holds answers; the cache key does not include the reasoning settings, so archive earlier answers first")
        return 2
    system, items = trial_items(m)
    worst = rough_cost(m, system, items, int(m["max_tokens"]))
    if worst > float(m["trial_cap_usd"]):
        print(f"refusing: worst-case trial cost USD {worst:.2f} exceeds the cap {m['trial_cap_usd']}")
        return 2
    ks = key_status()
    if ks["http"] != 200 or (ks["limit_remaining"] is not None and ks["limit_remaining"] < worst):
        print(f"refusing: key check {ks}; the remaining limit must cover the worst case USD {worst:.2f}")
        return 2
    use_folder(OUT)
    cache = fc.load_cache()
    r = run_trial(m, system, items, cache, caller(fc.get_key(m["key_env"])))
    print(json.dumps(r))
    return 0


def cmd_report(_a) -> int:
    m = cfg()
    use_folder(OUT)
    if not trial_conditions(m):
        print("no trial conditions chosen yet; nothing to report")
        return 2
    system, items = trial_items(m)
    f = feasibility(m, system, items)
    f["reasoning"] = reasoning_settings(m)
    print(json.dumps(f, indent=1))
    (OUT / "trial_feasibility.json").write_text(json.dumps(f, indent=1), encoding="utf-8")
    ids = sorted({r for _c, r, _p in items})
    ctx = dev_context(ids)
    man = export_benchmark(m, system, items, dev_meta(ids, ctx), "trial", OUT / "benchmark_trial", {"feasibility": f})
    print(f"benchmark files: {OUT / 'benchmark_trial'} ({man['calls']} calls, {man['answered_strict']} answered, billed USD {man['billed_cost_usd']})")
    s = trial_scoring(m, system, items, ctx)              # descriptive; the feasibility rule above does not use it
    if s is None:
        print("trial scoring: no condition has all its rows; not scored")
        return 0
    (OUT / "trial_scoring.json").write_text(json.dumps(s, indent=1, default=float), encoding="utf-8")
    print("\n".join(ways_md(f"Trial, {s['rows']} dev rows, {s['labels']} ({s['case_type_note']})", s["three_ways"], s["conditions"])
                    + ["Probability equal to the shown claimant rate:", ""] + rate_md(s["shown_rate"])))
    return 0


def prompt_sha(system: str, prompt: str) -> str:
    return hashlib.sha256((system + "\n\x00\n" + prompt).encode("utf-8")).hexdigest()


def billed(system: str, items) -> tuple[float, int]:
    """Billed USD (OpenRouter usage.cost of the latest logged call per prompt) and the number of such calls, for these items."""
    shas = {prompt_sha(system, p) for _c, _r, p in items}
    last = {}
    if SIDE.exists():
        for x in SIDE.read_text(encoding="utf-8").splitlines():
            if x.strip():
                s = json.loads(x)
                if s["prompt_sha256"] in shas:
                    last[s["prompt_sha256"]] = s
    return sum(float((s.get("usage") or {}).get("cost") or 0) for s in last.values()), len(last)


def set_aside(keys: set[str]) -> None:
    """Moves cached rows that got no model reply (refused request, credit, network or server failure) out of the cache into refused_attempts.jsonl,
    so the row is called again later instead of being counted wrong."""
    rows = [json.loads(x) for x in fc.CACHE.read_text(encoding="utf-8").splitlines() if x.strip()]
    with (fc.CACHE_DIR / "refused_attempts.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            if r["key"] in keys:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with fc.CACHE.open("w", encoding="utf-8") as f:
        for r in rows:
            if r["key"] not in keys:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_heldout_blocks(m: dict, system: str, items, trial: dict, fake, log=print) -> dict:
    """Blocks of heldout_block calls. Before a block: stop if spent + 1.5 x trial cost per call x calls left in the block would pass the cap.
    After a block: rows with no model reply are set aside and the run stops; after the first block: stop if its cost per call exceeds
    heldout_first_block_cost_ratio_max x the trial's, or more than heldout_first_block_failure_max of its calls have no strict answer or did not
    finish (a marker file then blocks the run until the author decides, with a dated line)."""
    marker = fc.CACHE_DIR / "heldout_first_block_failed.json"
    if marker.exists():
        return {"status": "blocked_by_first_block_check", "detail": json.loads(marker.read_text(encoding="utf-8"))}
    cap, size = float(m["heldout_cap_usd"]), int(m["heldout_block"])
    trial_per = float(trial["cost_usd"]) / int(trial["calls"])
    key = lambda c, r, p: fc.cache_key(m["provider"], m["model_id"], c, r, system, p)  # noqa: E731
    blocks = [items[k:k + size] for k in range(0, len(items), size)]
    for bi, blk in enumerate(blocks):
        cache = fc.load_cache()
        todo = [it for it in blk if key(*it) not in cache]
        if not todo:
            continue
        spent, _n = billed(system, [it for it in items if key(*it) in cache])
        if spent + 1.5 * trial_per * len(todo) > cap:
            return {"status": "stopped_at_cap", "block": bi, "spent_usd": round(spent, 4), "cap_usd": cap, "left": sum(1 for it in items if key(*it) not in cache)}
        log(f"block {bi + 1}/{len(blocks)}: {len(todo)} calls (spent so far USD {spent:.4f})")
        fh.run_until_done(m, todo, system, cache, int(m["workers"]), fake=fake, log=log)
        cache = fc.load_cache()
        got = [cache.get(key(*it)) for it in todo]
        noreply = {g["key"] for g in got if g and g["raw"] is None and g["error"]}
        if noreply:
            set_aside(noreply)
            errs = sorted({str(g["error"])[:80] for g in got if g and g["key"] in noreply})
            return {"status": "stopped_no_model_reply", "block": bi, "rows_set_aside": len(noreply), "errors": errs}
        if bi == 0:
            cost, n = billed(system, todo)
            per = cost / max(n, 1)
            fail = sum(1 for g in got if g is None or g["parsed_strict"] is None or g["finish"] != "stop") / len(todo)
            chk = {"block_calls": len(todo), "cost_per_call_usd": round(per, 6), "trial_cost_per_call_usd": round(trial_per, 6),
                   "ratio": round(per / trial_per, 3), "ratio_max": float(m["heldout_first_block_cost_ratio_max"]),
                   "no_answer_or_not_finished": round(fail, 4), "failure_max": float(m["heldout_first_block_failure_max"])}
            log("first-block check " + json.dumps(chk))
            if per > chk["ratio_max"] * trial_per or fail > chk["failure_max"]:
                marker.write_text(json.dumps(chk, indent=1), encoding="utf-8")
                return {"status": "stopped_first_block_check", **chk}
    cache = fc.load_cache()
    spent, _n = billed(system, items)
    return {"status": "complete" if all(key(*it) in cache for it in items) else "incomplete", "spent_usd": round(spent, 4)}


def cmd_heldout(a) -> int:
    m = cfg()
    if not a.go:
        print("refusing: pass --go")
        return 2
    if not registered(MARK_HELDOUT):
        print(f"refusing: no '{MARK_HELDOUT}' entry in {PREREG}")
        return 2
    tf = OUT / "trial_feasibility.json"
    t = json.loads(tf.read_text(encoding="utf-8")) if tf.exists() else {}
    if not t.get("eligible"):
        print("refusing: the trial has not passed its feasibility rule (trial, then report)")
        return 2
    if thinking_refusal(m):
        print(thinking_refusal(m))
        return 2
    if t.get("reasoning") != reasoning_settings(m):
        print(f"refusing: the passed trial used reasoning {t.get('reasoning')}, the config now says {reasoning_settings(m)}; rerun the trial with these settings")
        return 2
    if m.get("heldout_cap_usd") is None:
        print("refusing: heldout_cap_usd is not set in models.yaml (the author sets it after the trial)")
        return 2
    hsys, hitems, _rows = heldout_items(m)
    proj = round(t["cost_usd"] / t["calls"] * len(hitems) * 1.15, 2)
    if proj > float(m["heldout_cap_usd"]):
        print(f"refusing: projected USD {proj} exceeds the cap {m['heldout_cap_usd']}")
        return 2
    ks = key_status()
    if ks["http"] != 200 or (ks["limit_remaining"] is not None and ks["limit_remaining"] < proj):
        print(f"refusing: key check {ks}; the remaining limit must cover the projected USD {proj}")
        return 2
    use_folder(OUT)
    print(json.dumps({"model": m["model_id"], "calls": len(hitems), "projected_usd": proj, "cap_usd": float(m["heldout_cap_usd"]), "workers": m["workers"]}), flush=True)
    r = run_heldout_blocks(m, hsys, hitems, t, caller(fc.get_key(m["key_env"])), log=lambda s: print(s, flush=True))
    print(json.dumps(r))
    export_heldout(m)                                     # every reply so far into the (private) benchmark folder, whatever the status
    return 0 if r["status"] == "complete" else 3


def cmd_status(_a) -> int:
    m = cfg()
    use_folder(OUT)
    hsys, hitems, _rows = heldout_items(m)
    cache = fc.load_cache()
    got = [(c, cache.get(fc.cache_key(m["provider"], m["model_id"], c, r, hsys, p))) for c, r, p in hitems]
    print(json.dumps({c: {"cached": sum(1 for cc, v in got if cc == c and v), "of": len(_rows)} for c in m["heldout_conditions"]}))
    return 0


def cmd_analyse(_a) -> int:
    use_folder(OUT)
    return 0 if analyse(cfg(), RESULT_MD) is not None else 3


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "dry", "key", "report", "status", "analyse", "export"):
        sp.add_parser(name)
    for name in ("trial", "heldout"):
        sp.add_parser(name).add_argument("--go", action="store_true")
    a = ap.parse_args()
    use_folder(OUT)
    return {"plan": cmd_plan, "dry": cmd_dry, "key": cmd_key, "trial": cmd_trial, "report": cmd_report, "heldout": cmd_heldout,
            "status": cmd_status, "analyse": cmd_analyse, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
