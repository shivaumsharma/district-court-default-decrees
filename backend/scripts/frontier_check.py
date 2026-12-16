"""Paper 1 frontier check: the FROZEN prompt on large hosted models, with (A) and without (B) the case-type line.

Phase 1-2 only: this file can run the feasibility pilot on DEVELOPMENT rows. It has no held-out code path on purpose; Phase 4 is written only after
research/paper/frontier_check/FREEZE.md exists and the author has said "go".

  python -X utf8 -m scripts.frontier_check dry                      (no network: fake responder; tests cache, parsing, limiter)
  python -X utf8 -m scripts.frontier_check pilot --n 20             (network; 20 dev rows x 2 conditions x every pilot model in models.yaml)
  python -X utf8 -m scripts.frontier_check summary                  (feasibility table from the cache; NO accuracy or MCC)

Rules enforced here: prompts are built by the existing functions (A = paper1_bundle.bundle_prompt, B = arms_run.no_line_prompt, system = paper1_second_run.system_prompt(True));
temperature 0; one model per cache key; no key rotation; the returned model id is stored with every row; a model never fills another model's rows;
the answer is accepted exactly as backend/scripts/arms_run.py accepts it (boolean claimant_prevails and a probability in [0, 1]).
Cache: data_cache/paper1/frontier/cache.jsonl (append-only, keyed by provider, model_id, condition, row_id, sha256(system + prompt)).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics as st
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

sys.path.insert(0, ".")
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "research" / "paper" / "frontier_check" / "models.yaml"
CACHE_DIR = ROOT / "backend" / "data_cache" / "paper1" / "frontier"
CACHE = CACHE_DIR / "cache.jsonl"
ENV_FILE = ROOT / "backend" / ".env"
CONDITIONS = ("A", "B")
_lock = threading.Lock()


# ---------------------------------------------------------------- config and keys
def load_config() -> dict:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    d = cfg.get("defaults", {})
    for m in cfg["models"]:
        for k, v in d.items():
            m.setdefault(k, v)
    return cfg


def get_key(env_name: str) -> str:
    """The key comes from the process environment, else from backend/.env. It is never printed or logged."""
    if os.environ.get(env_name):
        return os.environ[env_name]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            m = re.match(rf"^\s*{re.escape(env_name)}\s*=\s*(.*?)\s*$", line)
            if m:
                return m.group(1).strip("\"'")
    return ""


# ---------------------------------------------------------------- answer acceptance (copied from arms_run.cmd_run.one; do not change)
def accept(got) -> dict | None:
    try:
        p = float(got.get("claimant_win_probability")) if isinstance(got, dict) else None
    except (TypeError, ValueError):
        p = None
    if isinstance(got, dict) and isinstance(got.get("claimant_prevails"), bool) and p is not None and 0.0 <= p <= 1.0:
        return {"claimant_prevailed_ai": got["claimant_prevails"], "claimant_win_probability": p, "reason": got.get("reason")}
    return None


def parse_strict(content):
    """Same as backend/app/llm/providers/openai.py: json.loads of the message content, else None."""
    try:
        return json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None


def parse_lenient(content):
    """Secondary, reported separately: strip a code fence or take the first {...} block. Never used to replace a strict failure silently."""
    if not isinstance(content, str):
        return None
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    block = re.search(r"\{.*\}", s, re.S)
    for cand in (s, block.group(0) if block else None):
        if cand:
            try:
                return json.loads(cand)
            except json.JSONDecodeError:
                continue
    return None


# ---------------------------------------------------------------- cache
def cache_key(provider: str, model_id: str, cond: str, row_id: str, system: str, prompt: str) -> str:
    return "|".join([provider, model_id, cond, row_id, hashlib.sha256((system + "\n\x00\n" + prompt).encode("utf-8")).hexdigest()])


def load_cache() -> dict:
    out = {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def append_cache(row: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with _lock, CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- limiter and daily budget
class Limiter:
    """Sliding one-minute windows for requests and tokens, plus a daily request budget counted from the cache (UTC day)."""

    def __init__(self, m: dict, cache: dict):
        self.m, self.reqs, self.toks = m, deque(), deque()
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self.used_today = sum(1 for r in cache.values() if r["provider"] == m["provider"] and r["model_id"] == m["model_id"] and r["ts"][:10] == today)

    def budget_left(self) -> bool:
        return self.m.get("rpd") is None or self.used_today < self.m["rpd"]

    def wait(self, est_tokens: int) -> None:
        while True:
            now = time.time()
            while self.reqs and now - self.reqs[0] > 60:
                self.reqs.popleft()
            while self.toks and now - self.toks[0][0] > 60:
                self.toks.popleft()
            rpm, tpm = self.m.get("rpm"), self.m.get("tpm")
            ok_r = rpm is None or len(self.reqs) < rpm
            ok_t = tpm is None or sum(t for _, t in self.toks) + est_tokens <= tpm or not self.toks
            if ok_r and ok_t:
                return
            time.sleep(1.0)

    def note(self, tokens: int) -> None:
        now = time.time()
        self.reqs.append(now)
        self.toks.append((now, tokens))
        self.used_today += 1


# ---------------------------------------------------------------- one call
def call_model(m: dict, system: str, prompt: str, key: str, fake=None) -> dict:
    """One chat call with retries (429 and 5xx, exponential backoff). Returns a result dict; never raises, never swaps the model."""
    if fake is not None:
        return fake(m, system, prompt)
    body = {"model": m["model_id"], "temperature": m["temperature"], "max_tokens": m["max_tokens"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    json_mode = bool(m.get("json_mode", True))
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    headers = {"Content-Type": "application/json", "User-Agent": "paper1-frontier-check/1.0"}
    if m.get("auth_style") == "api-key":          # Azure OpenAI uses an api-key header; everything else uses a bearer token
        headers["api-key"] = key
    else:
        headers["Authorization"] = f"Bearer {key}"
    params = m.get("query") or None               # for example {"api-version": "2024-10-21"} on Azure
    t0, err = time.time(), None
    for attempt in range(6):
        try:
            r = requests.post(m["base_url"] + "/chat/completions", headers=headers, params=params, json=body, timeout=240)
        except requests.RequestException as e:
            err = f"network:{type(e).__name__}"
            time.sleep(min(60, 2 ** attempt * 3))
            continue
        if r.status_code == 400 and json_mode and "response_format" in r.text:
            json_mode = False
            body.pop("response_format", None)
            err = "json_mode_rejected_retried_without"
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            err = f"http_{r.status_code}"
            wait = float(r.headers.get("retry-after", 0) or 0) or min(90, 2 ** attempt * 5)
            time.sleep(wait)
            continue
        if r.status_code != 200:
            return {"error": f"http_{r.status_code}:{r.text[:200]}", "content": None, "returned_model": None, "usage": None,
                    "finish": None, "latency": round(time.time() - t0, 2), "json_mode_used": json_mode}
        d = r.json()
        ch = (d.get("choices") or [{}])[0]
        return {"error": err, "content": (ch.get("message") or {}).get("content"), "returned_model": d.get("model"), "usage": d.get("usage"),
                "finish": ch.get("finish_reason"), "latency": round(time.time() - t0, 2), "json_mode_used": json_mode}
    return {"error": f"gave_up_after_retries:{err}", "content": None, "returned_model": None, "usage": None, "finish": None,
            "latency": round(time.time() - t0, 2), "json_mode_used": json_mode}


def run_model(m: dict, items: list[tuple[str, str, str, str]], system: str, cache: dict, fake=None, log=print) -> dict:
    """items: (cond, row_id, prompt). Resumable: a cached key is never called again. Stops cleanly at the daily budget."""
    key = "FAKE" if fake else get_key(m["key_env"])
    if not key:
        return {"model": m["name"], "status": "no_key"}
    lim, done, stopped = Limiter(m, cache), 0, False
    for cond, rid, prompt in items:
        ck = cache_key(m["provider"], m["model_id"], cond, rid, system, prompt)
        if ck in cache:
            continue
        if not lim.budget_left():
            stopped = True
            break
        est = len(system + prompt) // 4 + 400
        lim.wait(est)
        res = call_model(m, system, prompt, key, fake)
        u = res.get("usage") or {}
        lim.note(int(u.get("total_tokens") or est))
        content = res["content"]
        strict, lenient = parse_strict(content), parse_lenient(content)
        row = {"key": ck, "provider": m["provider"], "model_id": m["model_id"], "requested_model": m["model_id"], "returned_model": res["returned_model"],
               "condition": cond, "row_id": rid, "prompt_sha256": hashlib.sha256((system + "\n\x00\n" + prompt).encode("utf-8")).hexdigest(),
               "raw": content, "parsed_strict": accept(strict), "parsed_lenient": accept(lenient),
               "tokens_in": u.get("prompt_tokens"), "tokens_out": u.get("completion_tokens"), "finish": res["finish"], "latency_s": res["latency"],
               "json_mode_used": res["json_mode_used"], "error": res["error"], "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        append_cache(row)
        cache[ck] = row
        done += 1
        if done % 10 == 0:
            log(f"  {m['name']}: {done} new calls")
    return {"model": m["name"], "status": "stopped_at_daily_budget" if stopped else "complete", "new_calls": done}


# ---------------------------------------------------------------- dev prompts (pilot only)
def dev_items(n: int, seed: int):
    import scripts.arms_run as ar
    import scripts.paper1_bundle as pb
    import scripts.paper1_second_run as sr

    ids = ar.dev_ids()
    ar.OUT.mkdir(parents=True, exist_ok=True)
    (ar.OUT / "_dev_ids.json").write_text(json.dumps(ids), encoding="utf-8")
    run, ext, pri = pb.load_subset_cases(str(ar.OUT / "_dev_ids.json"))
    byid = {c["case_id"]: c for c in run}
    random.seed(seed)
    pick = random.sample(ids, 50)[:n]   # the same 50-row draw used for the Phase 0 length check; the pilot uses its first n
    system = sr.system_prompt(True)
    items = []
    for i in pick:
        xc = sr.x_case(byid[i], ext[i])
        text, amount = xc["case_description"], xc["_x_amount"]
        items.append(("A", i, pb.bundle_prompt(text, amount, pri[i], None)))
        items.append(("B", i, ar.no_line_prompt(text, amount)))
    return system, items


def fake_responder(m, system, prompt):
    h = int(hashlib.sha256(prompt.encode()).hexdigest(), 16)
    modes = ["good", "fenced", "bad", "good"]
    mode = modes[h % 4]
    body = json.dumps({"claimant_prevails": bool(h % 2), "claimant_win_probability": 0.6, "reason": "stub"})
    content = {"good": body, "fenced": "```json\n" + body + "\n```", "bad": "I think the claimant wins."}[mode]
    return {"error": None, "content": content, "returned_model": m["model_id"], "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": 40, "total_tokens": len(prompt) // 4 + 40},
            "finish": "stop", "latency": 0.01, "json_mode_used": True}


# ---------------------------------------------------------------- commands
def cmd_dry(a) -> int:
    global CACHE_DIR, CACHE
    import tempfile
    CACHE_DIR = Path(tempfile.mkdtemp()); CACHE = CACHE_DIR / "cache.jsonl"
    cfg = load_config()
    system = "SYSTEM"
    items = [(c, f"row{i}", f"prompt {c} {i} " * 20) for i in range(6) for c in CONDITIONS]
    cache = {}
    m = {**cfg["models"][0], "rpm": 600, "rpd": 7, "tpm": None}
    r1 = run_model(m, items, system, cache, fake=fake_responder)
    r2 = run_model(m, items, system, cache, fake=fake_responder)   # resumes: same budget used up, no re-calls
    n = sum(1 for _ in CACHE.read_text().splitlines())
    ok_s = sum(1 for v in cache.values() if v["parsed_strict"]); ok_l = sum(1 for v in cache.values() if v["parsed_lenient"])
    print(json.dumps({"first": r1, "second": r2, "rows_in_cache_file": n, "strict_ok": ok_s, "lenient_ok": ok_l}))
    assert n == 7 and r1["status"] == "stopped_at_daily_budget" and ok_l >= ok_s
    print("dry OK")
    return 0


def cmd_pilot(a) -> int:
    cfg = load_config()
    system, items = dev_items(a.n, cfg["defaults"]["pilot_seed"])
    cache = load_cache()
    models = [m for m in cfg["models"] if m.get("pilot")]
    print(json.dumps({"rows": len(items) // 2, "calls_per_model": len(items), "models": [m["name"] for m in models]}), flush=True)
    results = []
    ths = [threading.Thread(target=lambda m=m: results.append(run_model(m, items, system, cache))) for m in models]
    [t.start() for t in ths]
    [t.join() for t in ths]
    print(json.dumps(results))
    return 0


def cmd_summary(a) -> int:
    cfg = load_config()
    rows = list(load_cache().values())
    print("| model | provider | free | rows | in tok/call | out tok/call | strict parse fail | lenient parse fail | median latency s | finish!=stop | returned id differs | cap | days for 3,932 calls |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in cfg["models"]:
        rr = [r for r in rows if r["provider"] == m["provider"] and r["model_id"] == m["model_id"]]
        if not rr:
            continue
        tin = [r["tokens_in"] for r in rr if r["tokens_in"]]; tout = [r["tokens_out"] for r in rr if r["tokens_out"]]
        lat = [r["latency_s"] for r in rr]
        sf = sum(1 for r in rr if not r["parsed_strict"]) / len(rr); lf = sum(1 for r in rr if not r["parsed_lenient"]) / len(rr)
        nonstop = sum(1 for r in rr if r["finish"] != "stop"); diff = sum(1 for r in rr if r["returned_model"] and r["returned_model"] != m["model_id"])
        calls, mean_in, mean_out = 3932, (st.mean(tin) if tin else 0), (st.mean(tout) if tout else 0)
        per_day_candidates = []
        if m.get("rpd"): per_day_candidates.append(m["rpd"])
        if m.get("tpm") and mean_in + mean_out: per_day_candidates.append(m["tpm"] * 60 * 24 / (mean_in + mean_out))
        if m.get("rpm"): per_day_candidates.append(m["rpm"] * 60 * 24)
        per_day = min(per_day_candidates) if per_day_candidates else float("inf")
        days = "unbounded by a cap seen" if per_day == float("inf") else f"{calls / per_day:.1f}"
        cap = ", ".join(f"{k} {m[k]}" for k in ("rpm", "rpd", "tpm") if m.get(k))
        print(f"| {m['model_id']} | {m['provider']} | {m['is_free']} | {len(rr)} | {mean_in:.0f} | {mean_out:.0f} | {sf:.0%} | {lf:.0%} | {st.median(lat):.1f} | {nonstop} | {diff} | {cap} | {days} |")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("dry").set_defaults(fn=cmd_dry)
    p = sp.add_parser("pilot"); p.add_argument("--n", type=int, default=20); p.set_defaults(fn=cmd_pilot)
    sp.add_parser("summary").set_defaults(fn=cmd_summary)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
