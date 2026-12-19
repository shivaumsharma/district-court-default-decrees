"""Paper 1, E-OPENROUTER-CAP-DIAG (written 18 Dec 2026, before any call): do the runaway development rows finish with a higher output cap?

At effort medium (2 of 20) and with a 1,024-token thinking budget that was not enforced (3 of 20), some development rows spent all 2,000 output
tokens on thinking and returned no answer. This sends those 3 development rows (condition A; never a held-out or test row) ONCE each with the trial's
request at reasoning effort medium (the budget is not sent: it was not enforced) and max_tokens raised to 8,000. Records per row: finish, reasoning
tokens, output tokens, billed cost, latency and the answer. No retries. Does not touch the answer cache.
Writes data_cache/paper1/openrouter/cap_diag/ (requests.json, responses.jsonl with the account id removed, summary.json).
Run:  python -m scripts.openrouter_cap_diag          (plan only, no call)
      python -m scripts.openrouter_cap_diag --go     (3 paid calls, worst case about USD 0.26)
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

import requests

import scripts.frontier_check as fc
import scripts.openrouter_check as oc

ROWS = ["[case number withheld]", "[case number withheld]", "[case number withheld]"]
CAP = 8000
OUT = oc.OUT / "cap_diag"


def main(go: bool) -> None:
    m = {**oc.cfg(), "reasoning_max_tokens": None, "reasoning_effort": "medium", "max_tokens": CAP}
    system, items = oc.trial_items(m, ["A"])
    pick = [(c, r, p) for c, r, p in items if r in ROWS]
    assert len(pick) == len(ROWS), "a runaway row is not among the trial's development rows"
    worst = sum((len(system + p) / 3.7) * m["price_in"] + CAP * m["price_out"] for _c, _r, p in pick) / 1e6
    bodies = {r: oc.request_body(m, system, p, True) for _c, r, p in pick}
    plan = {"rows": ROWS, "condition": "A", "request_without_messages": {k: v for k, v in next(iter(bodies.values())).items() if k != "messages"},
            "worst_case_usd": round(worst, 3)}
    print(json.dumps(plan, indent=1))
    if not go:
        print("plan only; nothing sent. Add --go to send the 3 calls.")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "requests.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    key = fc.get_key(m["key_env"])
    hdr = {"Content-Type": "application/json", "User-Agent": "paper1-frontier-check/1.0", "Authorization": f"Bearer {key}"}
    summary = {}
    for rid, body in bodies.items():
        t0 = time.time()
        try:
            r = requests.post(m["base_url"] + "/chat/completions", headers=hdr, json=body, timeout=900)
            status, text = r.status_code, r.text
        except requests.RequestException as e:
            status, text = None, f"network:{type(e).__name__}"
        lat = round(time.time() - t0, 2)
        try:
            d = json.loads(text)
        except ValueError:
            d = {"unparsed": text[:2000]}
        d = json.loads(oc.scrub(json.dumps(d)))
        with (OUT / "responses.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"row_id": rid, "http": status, "latency_s": lat, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "response": d}, ensure_ascii=False) + "\n")
        ch = (d.get("choices") or [{}])[0]
        u = d.get("usage") or {}
        content = (ch.get("message") or {}).get("content")
        summary[rid] = {"http": status, "latency_s": lat, "finish": ch.get("finish_reason"), "native_finish": ch.get("native_finish_reason"),
                        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), "completion_tokens": u.get("completion_tokens"),
                        "cost_usd": u.get("cost"), "answer_parsed": fc.accept(fc.parse_strict(content)) is not None, "answer": content,
                        "error": (d.get("error") or {}).get("message") if isinstance(d.get("error"), dict) else None}
        print(rid, json.dumps(summary[rid])[:300], flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("total cost USD", round(sum(float(s["cost_usd"] or 0) for s in summary.values()), 5))


if __name__ == "__main__":
    main("--go" in sys.argv)
