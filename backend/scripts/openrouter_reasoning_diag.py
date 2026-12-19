"""Paper 1, E-OPENROUTER-TRIAL follow-up: why did Gemini 4 Carbon report 0 reasoning tokens? (written 17 Dec 2026, before any call)

The trial (40 calls, google-ai-studio/flex, reasoning effort low, exclude true, JSON mode) returned native_tokens_reasoning 0 on every call and was billed
only for the visible answer. This sends ONE development row (the trial's first item, condition A; never a held-out or test row) four times, changing one
setting each time against the trial's request:

  D1 no_json_mode      : trial settings without response_format
  D2 effort_medium     : reasoning effort medium
  D3 explicit_budget   : reasoning {max_tokens: 1024} instead of an effort level
  D4 show_reasoning    : reasoning effort low with exclude false (thinking text returned)

Everything else is the trial's body (model, temperature 0, max_tokens 2000, provider routing, service_tier flex, usage). Each call is made once, with no
retry on any error. Writes data_cache/paper1/openrouter/reasoning_diag/: requests.json (bodies without the messages), responses.jsonl (full responses,
account id removed), generation_stats.jsonl (OpenRouter's free per-generation stats, including Google's native reasoning token count), summary.json.
Does not touch the trial cache. Run:  python -m scripts.openrouter_reasoning_diag            (plan only, no call)
                                      python -m scripts.openrouter_reasoning_diag --go       (4 paid calls, under USD 0.10)
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
from datetime import datetime, timezone

import requests

import scripts.frontier_check as fc
import scripts.openrouter_check as oc

OUT = oc.OUT / "reasoning_diag"


def variants(base: dict) -> dict[str, dict]:
    v = {}
    b = copy.deepcopy(base); b.pop("response_format", None); v["D1_no_json_mode"] = b
    b = copy.deepcopy(base); b["reasoning"] = {"effort": "medium", "exclude": True}; v["D2_effort_medium"] = b
    b = copy.deepcopy(base); b["reasoning"] = {"max_tokens": 1024, "exclude": True}; v["D3_explicit_budget"] = b
    b = copy.deepcopy(base); b["reasoning"] = {"effort": "low", "exclude": False}; v["D4_show_reasoning"] = b
    return v


def main(go: bool) -> None:
    m = oc.cfg()
    system, items = oc.trial_items(m, ["A"])
    cond, rid, prompt = items[0]
    base = oc.request_body(m, system, prompt, bool(m.get("json_mode", True)))
    vs = variants(base)
    sha = hashlib.sha256((system + "\n\x00\n" + prompt).encode("utf-8")).hexdigest()
    plan = {"row_id": rid, "condition": cond, "prompt_sha256": sha, "prompt_chars": len(system + prompt),
            "trial_request": {k: x for k, x in base.items() if k != "messages"},
            "variants": {n: {k: x for k, x in b.items() if k != "messages"} for n, b in vs.items()},
            "worst_case_usd": round(4 * ((len(system + prompt) // 4) * m["price_in"] + m["max_tokens"] * m["price_out"]) / 1e6, 3)}
    print(json.dumps(plan, indent=1))
    if not go:
        print("plan only; nothing sent. Add --go to send the 4 calls.")
        return
    if rid.startswith(("H", "TEST")) or "heldout" in rid.lower():
        sys.exit("refused: not a development row")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "requests.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    key = fc.get_key(m["key_env"])
    hdr = {"Content-Type": "application/json", "User-Agent": "paper1-frontier-check/1.0", "Authorization": f"Bearer {key}"}
    summary = {}
    for name, body in vs.items():
        t0 = time.time()
        try:
            r = requests.post(m["base_url"] + "/chat/completions", headers=hdr, json=body, timeout=600)
            status, text = r.status_code, r.text
        except requests.RequestException as e:
            status, text = None, f"network:{type(e).__name__}"
        lat = round(time.time() - t0, 2)
        try:
            d = json.loads(text)
        except ValueError:
            d = {"unparsed": oc.scrub(text[:2000])}
        d = json.loads(oc.scrub(json.dumps(d)))
        with (OUT / "responses.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"variant": name, "http": status, "latency_s": lat, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "response": d}, ensure_ascii=False) + "\n")
        ch = (d.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        u = d.get("usage") or {}
        stats = {}
        if d.get("id"):
            time.sleep(3)
            g = requests.get(m["base_url"] + "/generation", params={"id": d["id"]}, headers=hdr, timeout=60)
            stats = (g.json() or {}).get("data") or {}
            with (OUT / "generation_stats.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"variant": name, "http": g.status_code, "stats": stats}, ensure_ascii=False) + "\n")
        summary[name] = {"http": status, "latency_s": lat, "finish": ch.get("finish_reason"), "native_finish": ch.get("native_finish_reason"),
                         "completion_tokens": u.get("completion_tokens"), "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                         "native_tokens_reasoning": stats.get("native_tokens_reasoning"), "native_tokens_completion": stats.get("native_tokens_completion"),
                         "cost_usd": u.get("cost"), "reasoning_text_chars": len(msg.get("reasoning") or ""),
                         "reasoning_details": len(msg.get("reasoning_details") or []), "answer": msg.get("content"),
                         "error": (d.get("error") or {}).get("message") if isinstance(d.get("error"), dict) else None}
        print(name, json.dumps(summary[name])[:400])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("total cost USD", round(sum(float(s["cost_usd"] or 0) for s in summary.values()), 6))


if __name__ == "__main__":
    main("--go" in sys.argv)
