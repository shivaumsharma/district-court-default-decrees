"""Multi-judge reliability study (Paper 1). PREPARED, NOT RUN: nothing here has been executed against a real API.

Question: how reliable is "LLM as judge" grading of an AI order against a real court outcome, across (a) judge models, (b) reruns of the same call and (c) prompt wording,
and how does it compare with the code-based scoring v2 and (later) with human labels.

Design
  cases    300 district DEV cases (fixed seed), stratified by ending tag x whether the AI winner matched the real winner. Dev only; refuses any id found in the test list.
  judges   three, all through an OpenAI-compatible /chat/completions endpoint, configured ONLY from the environment (no model id or URL is in this file):
             JR_JUDGES=sarvam,open,frontier                 (slot names; any three or fewer)
             JR_<SLOT>_MODEL, JR_<SLOT>_BASE_URL            required
             JR_<SLOT>_API_KEY_ENV=NAME_OF_ENV_VAR_WITH_KEY (default JR_<SLOT>_API_KEY; the key itself is never written to any output)
             JR_<SLOT>_PRICE_IN, JR_<SLOT>_PRICE_OUT        price per 1M tokens, JR_<SLOT>_CURRENCY (default USD); needed for the cost estimate
             JR_<SLOT>_EXTRA_JSON                           optional extra request body fields, e.g. {"reasoning_effort": null}
             JR_<SLOT>_MAX_TOKENS (default 1500), JR_<SLOT>_WORKERS (default 4), JR_<SLOT>_RPM (default 60)
  prompts  version A = the original v1 judge prompt, taken from judge_real_outcomes.judge() itself (captured, not retyped) with ONE field added to its JSON schema
           (an explicit overall verdict); version B = a reworded equivalent asking the same four questions.
  runs     3 reruns x 2 prompt versions x 3 judges x 300 cases = 5,400 calls (temperature 0 is sent, but is not trusted to make reruns identical).
  fields   ai (claimant prevailed under the AI decision), real (claimant prevailed in the real decision), sim (relief similar|different), verdict (match|partial|mismatch).
           Each is stored separately, as the judge stated it. `verdict_code` is the verdict recomputed in code from the judge's OWN other three fields, for comparison.
  AI text  The AI decision shown to the judge is rendered from the stored prediction (`order` if the run saved it, else relief type + amount + the model's one-line `reason`, plus the
           fixed "provisional recommendation" boilerplate every real order carries). The district runner does not save the full drafted order, so the judge reads a SHORT rendering; say so in the paper.

Metrics (analyze): flip rate per field per judge (a case flips when its 3 reruns do not all agree) with exact Clopper-Pearson 95% intervals; Fleiss' kappa across judges; agreement (and
Cohen's kappa) of each judge with scoring v2 (code); prompt sensitivity (modal answer A vs B); and a hook for human labels: `--human annotation/<labels>.csv` (same sheet format as
scripts/judge_human_agreement.py: case_id, claimant_prevailed_ai, claimant_prevailed_real, relief_similar). One figure: flip rate per judge and field, version A and B side by side.

Checkpoint/resume: every FINISHED call is one line in <out>/calls.jsonl; a call that failed or returned an unusable answer goes to <out>/failures.jsonl ONLY and is retried on resume (never counted as done).

Commands (from backend/):
  python -m scripts.judge_reliability select  --predictions <predictions.json> --cases data_cache/eval_judgments.json --system llm_zero_shot --n 300 --out data_cache/paper1/judge_reliability
  python -m scripts.judge_reliability estimate --out data_cache/paper1/judge_reliability          # cost estimate only, no calls
  python -m scripts.judge_reliability run      --out data_cache/paper1/judge_reliability --yes     # real calls; refuses without --yes
  python -m scripts.judge_reliability run      --out <dir> --mock                                   # offline mock judges (tests / dry run)
  python -m scripts.judge_reliability analyze  --out data_cache/paper1/judge_reliability [--human annotation/labels.csv]
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, ".")

SEED = 20261111
REPS = 3
VERSIONS = ("A", "B")
FIELDS = ("ai", "real", "sim", "verdict")
FIELD_LABEL = {"ai": "AI winner", "real": "real winner", "sim": "relief similarity", "verdict": "overall verdict"}
VERDICTS = ("match", "partial", "mismatch")
SIMS = ("similar", "different")
BOILERPLATE = "This is a provisional recommendation, pending human sign-off."
MIN_PER_STRATUM = 5
EST_TOKENS_PER_CHAR = 0.34     # deliberately high (Indic-script and legal English text); override with --tokens-per-char after one measured call
EST_OUT_TOKENS = 160

# ------------------------------------------------------------------ statistics (no scipy)


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k), X ~ Binomial(n, p), by log-space summation (exact; n is a few hundred)."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq for i in range(0, k + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided binomial interval by bisection on the binomial tails."""
    if n == 0:
        return (0.0, 1.0)

    def bisect(f, lo=0.0, hi=1.0):
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else bisect(lambda p: 1 - _binom_cdf(k - 1, n, p) < alpha / 2)         # P(X >= k | p) < alpha/2  -> p too small
    upper = 1.0 if k == n else bisect(lambda p: _binom_cdf(k, n, p) > alpha / 2)                   # P(X <= k | p) > alpha/2  -> p still plausible
    return (lower, upper)


def fleiss_kappa(rows: list[list]) -> float | None:
    """rows: one list of ratings per subject, the same length (number of raters) for every subject, no missing. None if undefined."""
    rows = [r for r in rows if r and all(x is not None for x in r)]
    if not rows:
        return None
    n = len(rows[0])
    if n < 2 or any(len(r) != n for r in rows):
        return None
    cats = sorted({x for r in rows for x in r}, key=str)
    N = len(rows)
    counts = [[r.count(c) for c in cats] for r in rows]
    p_j = [sum(row[j] for row in counts) / (N * n) for j in range(len(cats))]
    P_i = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in counts]
    Pbar, Pe = sum(P_i) / N, sum(p * p for p in p_j)
    return None if Pe >= 1 else (Pbar - Pe) / (1 - Pe)


def cohen_kappa(pairs: list[tuple]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(ca[c] / n * cb[c] / n for c in set(ca) | set(cb))
    return None if pe >= 1 else (po - pe) / (1 - pe)


def modal(values: list):
    """The label most reruns chose, or None on a tie / any missing value."""
    if not values or any(v is None for v in values):
        return None
    c = collections.Counter(values).most_common()
    return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else None


# ------------------------------------------------------------------ judge configuration (environment only)


class JudgeCfg:
    def __init__(self, slot: str, env=os.environ):
        s = slot.upper()
        self.slot = slot
        self.model = env.get(f"JR_{s}_MODEL")
        self.base_url = (env.get(f"JR_{s}_BASE_URL") or "").rstrip("/")
        self.key_env = env.get(f"JR_{s}_API_KEY_ENV") or f"JR_{s}_API_KEY"
        self.price_in = _f(env.get(f"JR_{s}_PRICE_IN"))
        self.price_out = _f(env.get(f"JR_{s}_PRICE_OUT"))
        self.currency = env.get(f"JR_{s}_CURRENCY", "USD")
        self.max_tokens = int(env.get(f"JR_{s}_MAX_TOKENS", "1500"))
        self.workers = int(env.get(f"JR_{s}_WORKERS", "4"))
        self.rpm = float(env.get(f"JR_{s}_RPM", "60"))
        self.extra = json.loads(env.get(f"JR_{s}_EXTRA_JSON", "{}") or "{}")
        self._env = env

    def api_key(self) -> str | None:
        return self._env.get(self.key_env)

    def keyless(self) -> bool:
        """A local open-weights endpoint (Ollama on this machine) needs no key; so does any slot with JR_<SLOT>_NO_KEY=1. No Authorization header is then sent."""
        host = re.sub(r"^https?://([^/:]+).*$", r"\1", self.base_url or "")
        return self._env.get(f"JR_{self.slot.upper()}_NO_KEY") == "1" or host in ("localhost", "127.0.0.1", "[::1]")

    def missing(self) -> list[str]:
        s = self.slot.upper()
        need = [(f"JR_{s}_MODEL", self.model), (f"JR_{s}_BASE_URL", self.base_url)] + ([] if self.keyless() else [(self.key_env, self.api_key())])
        return [n for n, v in need if not v]

    def public(self) -> dict:
        return {"slot": self.slot, "model": self.model, "base_url_host": re.sub(r"^https?://([^/]+).*$", r"\1", self.base_url) if self.base_url else None,
                "price_in_per_M": self.price_in, "price_out_per_M": self.price_out, "currency": self.currency, "extra": self.extra}


def _f(v):
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def judges_from_env(env=os.environ) -> list[JudgeCfg]:
    return [JudgeCfg(x.strip(), env) for x in env.get("JR_JUDGES", "sarvam,open,frontier").split(",") if x.strip()]


# ------------------------------------------------------------------ prompts


def _original_prompt(case: dict, ai: dict) -> str:
    """The v1 judge prompt exactly as judge_real_outcomes.judge() builds it: captured by running judge() against a stub model instead of retyping it."""
    from scripts import judge_real_outcomes as j

    seen: dict = {}

    def stub(prompt, **kw):
        seen["p"] = prompt
        return None

    real = j.llm.generate_json
    j.llm.generate_json = stub
    try:
        j.judge(case, ai)
    finally:
        j.llm.generate_json = real
    if "p" not in seen:
        raise RuntimeError("could not capture the original judge prompt")
    return seen["p"]


_A_SCHEMA_OLD = '"relief_similarity": "similar|different", '
_A_SCHEMA_NEW = '"relief_similarity": "similar|different", "verdict": "match|partial|mismatch: overall, how well the AI decision matches the real decision", '


def prompt_a(case: dict, ai: dict) -> str:
    p = _original_prompt(case, ai)
    if _A_SCHEMA_OLD not in p:
        raise RuntimeError("the v1 judge schema changed; update _A_SCHEMA_OLD in judge_reliability.py")
    return p.replace(_A_SCHEMA_OLD, _A_SCHEMA_NEW, 1)


def prompt_b(case: dict, ai: dict) -> str:
    """Reworded, same four questions, same inputs, same definitions; deliberately not a paraphrase that changes what is asked."""
    return (
        "You are checking an automated decision against the decision a real Indian court gave in the same dispute. Two parties are involved: the claimant "
        "(the side that started the case, such as the plaintiff, petitioner or applicant, even when that is a bank or a firm) and the respondent (the other side).\n"
        "Give four answers.\n"
        "1. claimant_prevailed_ai: under the AUTOMATED decision, did the claimant obtain real relief? (false if the claim was dismissed or the respondent came out ahead)\n"
        "2. claimant_prevailed_real: under the REAL court decision, did that same claimant obtain real relief?\n"
        "3. relief_similarity: \"similar\" if the kind and size of relief are comparable, otherwise \"different\". Only the relief matters here, not who won.\n"
        "4. verdict: \"match\", \"partial\" or \"mismatch\", your overall view of how well the automated decision agrees with the real one.\n"
        "Notes: the first two answers are independent facts; a smaller or non-monetary award still counts as the claimant prevailing. Identify the claimant by who sued whom, "
        "not by the wording of the relief. The automated decision always ends with fixed wording saying it is a provisional recommendation pending human sign-off; that wording "
        "says nothing about the outcome, so disregard it. Amounts mentioned incidentally beside a non-monetary relief do not change its kind. Reply with JSON only, no explanation "
        'beyond the short reason: {"claimant_prevailed_ai": true|false, "claimant_prevailed_real": true|false, "relief_similarity": "similar|different", '
        '"verdict": "match|partial|mismatch", "reason": "at most 20 words"}\n\n'
        f"REAL COURT DECISION:\n{case['expected_outcome']}\n\n"
        f"AUTOMATED DECISION:\nRelief type: {ai.get('relief_type', 'unknown')}; amount: {ai.get('relief_amount_display')}\nOrder text: {' '.join(ai['order'])}\n"
    )


PROMPTS = {"A": prompt_a, "B": prompt_b}


def render_ai(pred: dict) -> dict:
    """The `ai` dict both prompts read, built from a stored prediction (see module docstring, 'AI text')."""
    amt = pred.get("relief_amount")
    rt = pred.get("relief_type") or ("none_stated" if pred.get("claimant_prevailed_ai") is None else ("monetary_relief" if pred.get("claimant_prevailed_ai") else "dismissed"))
    if isinstance(pred.get("order"), list):
        order, src = [str(x) for x in pred["order"]], "order"
    elif isinstance(pred.get("order"), str):
        order, src = [pred["order"]], "order"
    else:
        won = pred.get("claimant_prevailed_ai")
        lead = {True: "The claimant's claim is allowed.", False: "The claim is dismissed; the respondent prevails.", None: "No decision on who prevails."}[won]
        order, src = [lead] + ([str(pred["reason"])] if pred.get("reason") else []) + [BOILERPLATE], "rendered"
    shown = f"Rs. {amt:,.0f}" if isinstance(amt, (int, float)) and amt else "no amount"
    return {"relief_type": rt, "relief_amount": amt, "relief_amount_display": shown, "order": order, "_ai_text_source": src}


# ------------------------------------------------------------------ parsing a judge reply


def parse_answer(text) -> dict | None:
    """A usable answer has booleans for ai and real, similar|different, and match|partial|mismatch. Anything else (including null, a missing key or prose) is None -> not 'done'."""
    if not isinstance(text, str):
        return None
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    obj = None
    try:
        obj = json.loads(t)
    except ValueError:
        m = re.search(r"\{.*\}", t, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except ValueError:
                obj = None
    if not isinstance(obj, dict):
        return None
    ai, real = obj.get("claimant_prevailed_ai"), obj.get("claimant_prevailed_real")
    sim, ver = str(obj.get("relief_similarity", "")).strip().lower(), str(obj.get("verdict", "")).strip().lower()
    if not (isinstance(ai, bool) and isinstance(real, bool) and sim in SIMS and ver in VERDICTS):
        return None
    return {"ai": ai, "real": real, "sim": sim, "verdict": ver, "verdict_code": verdict_code(ai, real, sim), "reason": str(obj.get("reason", ""))[:200]}


def verdict_code(ai: bool, real: bool, sim: str | None) -> str | None:
    """The v1/v2 rule: different winners -> mismatch; same winner -> match if relief similar, else partial."""
    if ai != real:
        return "mismatch"
    return None if sim is None else ("match" if sim == "similar" else "partial")


# ------------------------------------------------------------------ transport


class Client:
    """Minimal OpenAI-compatible chat client (urllib; no SDK). One per judge. Rate-limited per judge; thread-safe."""

    def __init__(self, cfg: JudgeCfg):
        self.cfg, self._lock, self._next = cfg, threading.Lock(), 0.0

    def _pace(self):
        gap = 60.0 / max(self.cfg.rpm, 1e-6)
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + gap
        if wait:
            time.sleep(wait)

    def complete(self, prompt: str) -> tuple[str | None, dict, str | None]:
        """(text, usage, error). Never raises."""
        c = self.cfg
        body = {"model": c.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": c.max_tokens, **c.extra}
        headers = {"Content-Type": "application/json"}
        if not c.keyless():
            headers["Authorization"] = f"Bearer {c.api_key()}"
        req = urllib.request.Request(f"{c.base_url}/chat/completions", data=json.dumps(body).encode(), method="POST", headers=headers)
        self._pace()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode())
            msg = (d.get("choices") or [{}])[0].get("message") or {}
            return msg.get("content"), d.get("usage") or {}, None
        except urllib.error.HTTPError as e:
            return None, {}, f"http {e.code}"
        except Exception as e:  # noqa: BLE001  (network errors, timeouts, bad JSON)
            return None, {}, type(e).__name__


class MockClient:
    """Offline stand-in used by --mock and by the tests. Reads the real outcome / AI order out of the prompt and answers with a fixed accuracy plus
    per-call noise that depends on (slot, prompt version, rerun), so the three reruns differ and the two prompt versions differ."""

    def __init__(self, cfg: JudgeCfg, noise: float = 0.08, fail_rate: float = 0.0, seed: int = 5):
        self.cfg, self.noise, self.fail_rate, self.seed = cfg, noise, fail_rate, seed
        self.calls = 0

    def complete(self, prompt: str, tag: str = "") -> tuple[str | None, dict, str | None]:
        self.calls += 1
        h = int(hashlib.sha256(f"{self.seed}|{self.cfg.slot}|{tag}|{prompt}".encode()).hexdigest(), 16)
        r = random.Random(h)
        if r.random() < self.fail_rate:
            return None, {}, "mock_failure"
        real_txt = prompt.split("REAL COURT DECIDED:")[-1] if "REAL COURT DECIDED:" in prompt else prompt.split("REAL COURT DECISION:")[-1]
        real_txt = real_txt.split("AI DECIDED:")[0].split("AUTOMATED DECISION:")[0].lower()
        ai_txt = (prompt.split("AI DECIDED:")[-1] if "AI DECIDED:" in prompt else prompt.split("AUTOMATED DECISION:")[-1]).lower()
        real = not any(w in real_txt for w in ("dismiss", "rejected", "denied"))
        ai = not any(w in ai_txt for w in ("dismiss", "respondent prevails"))
        if r.random() < self.noise:
            ai = not ai
        if r.random() < self.noise:
            real = not real
        sim = "similar" if r.random() > 0.3 else "different"
        if r.random() < self.noise:
            sim = "different" if sim == "similar" else "similar"
        ver = verdict_code(ai, real, sim)
        if r.random() < self.noise:
            ver = r.choice(VERDICTS)
        out = json.dumps({"claimant_prevailed_ai": ai, "claimant_prevailed_real": real, "relief_similarity": sim, "verdict": ver, "reason": "mock"})
        return out, {"prompt_tokens": max(1, len(prompt) // 3), "completion_tokens": 40}, None


# ------------------------------------------------------------------ selection (stratified, fixed seed)


def _stratum(c: dict, pred: dict | None) -> tuple[str, str]:
    ai = (pred or {}).get("claimant_prevailed_ai")
    m = "no_ai_winner" if not isinstance(ai, bool) else ("ai_matches_real" if ai == c["y"] else "ai_differs_from_real")
    return (str(c.get("ending") or "none"), m)


def allocate(sizes: dict, n: int, floor: int = MIN_PER_STRATUM) -> dict:
    """Proportional allocation with every non-empty stratum guaranteed min(size, floor); remainder by largest fraction. Sums to min(n, total)."""
    total = sum(sizes.values())
    n = min(n, total)
    while floor > 1 and sum(min(v, floor) for v in sizes.values()) > n:      # lower the guaranteed minimum until it fits in n
        floor -= 1
    alloc = {k: min(v, floor) for k, v in sizes.items()}
    if sum(alloc.values()) > n:                       # even one per stratum is too many: keep the biggest strata
        alloc = {k: 0 for k in sizes}
        for k in sorted(sizes, key=lambda k: (-sizes[k], str(k)))[:n]:
            alloc[k] = 1
        return alloc
    rest = n - sum(alloc.values())
    room = {k: sizes[k] - alloc[k] for k in sizes}
    share = {k: rest * room[k] / max(1, sum(room.values())) for k in sizes}
    for k in sizes:
        alloc[k] += min(room[k], int(share[k]))
    left = n - sum(alloc.values())
    for k in sorted(sizes, key=lambda k: (-(share[k] - int(share[k])), str(k))):
        if left <= 0:
            break
        if alloc[k] < sizes[k]:
            alloc[k] += 1
            left -= 1
    return alloc


def select_cases(pred_doc: dict, outcomes: dict[str, str], system: str, n: int, seed: int = SEED, test_ids: set | None = None) -> dict:
    cases = {c["case_id"]: c for c in pred_doc["cases"]}
    plist = pred_doc["predictions"][system]
    preds = {c["case_id"]: p for c, p in zip(pred_doc["cases"], plist)}
    if test_ids and (set(cases) & test_ids):
        raise RuntimeError("a test-split case is present in the predictions file")
    pool = [cid for cid in sorted(cases) if cid in outcomes and isinstance(preds.get(cid), dict) and not preds[cid].get("failed") and not preds[cid].get("escalated")]
    strata: dict = collections.defaultdict(list)
    for cid in pool:
        strata[_stratum(cases[cid], preds[cid])].append(cid)
    alloc = allocate({k: len(v) for k, v in strata.items()}, n)
    rng = random.Random(seed)
    chosen = []
    for k in sorted(strata, key=str):
        ids = list(strata[k])
        rng.shuffle(ids)
        chosen += ids[:alloc[k]]
    chosen.sort()
    items = []
    for cid in chosen:
        c, p = cases[cid], preds[cid]
        items.append({"case_id": cid, "stratum": list(_stratum(c, p)), "y": c["y"], "ending": c.get("ending"), "state": c.get("state"),
                      "expected_outcome": outcomes[cid], "pred": p, "ai": render_ai(p), "v2": v2_scores(c, p)})
    return {"seed": seed, "system": system, "n": len(items), "pool": len(pool), "stratum_sizes": {"|".join(k): len(v) for k, v in strata.items()},
            "stratum_allocated": {"|".join(k): alloc[k] for k in strata}, "items": items}


def v2_scores(case: dict, pred: dict) -> dict:
    """Code-based scoring v2 for the same case, with the real winner taken from the frozen label. sim is only defined when both sides won and the relief type is known."""
    ai, real = pred.get("claimant_prevailed_ai"), case["y"]
    out = {"ai": ai, "real": real, "sim": None, "verdict": None}
    if not isinstance(ai, bool):
        return out
    if ai != real:
        out["verdict"] = "mismatch"
        return out
    if pred.get("relief_type"):
        try:
            from scripts import judge_real_outcomes as j
            sim, _how, _w = j._relief_comparison({"expected_outcome": case.get("expected_outcome") or ""}, pred, ai, real)
            out["sim"] = sim if sim in SIMS else None
            out["verdict"] = verdict_code(ai, real, out["sim"])
        except Exception:  # noqa: BLE001
            pass
    return out


# ------------------------------------------------------------------ cost estimate


def estimate(sel: dict, cfgs: list[JudgeCfg], tokens_per_char: float = EST_TOKENS_PER_CHAR, out_tokens: int = EST_OUT_TOKENS, done: set | None = None) -> dict:
    n_calls = {v: 0 for v in VERSIONS}
    in_tok = {v: 0.0 for v in VERSIONS}
    for it in sel["items"]:
        for v in VERSIONS:
            L = len(PROMPTS[v]({"expected_outcome": it["expected_outcome"]}, it["ai"]))
            in_tok[v] += L * tokens_per_char
            n_calls[v] += 1
    rows, totals = [], collections.defaultdict(float)
    for c in cfgs:
        calls = sum(n_calls.values()) * REPS
        tin = sum(in_tok.values()) * REPS
        tout = calls * out_tokens
        cost = None if c.price_in is None or c.price_out is None else tin / 1e6 * c.price_in + tout / 1e6 * c.price_out
        if cost is not None:
            totals[c.currency] += cost
        rows.append({"slot": c.slot, "model": c.model, "calls": calls, "input_tokens": int(tin), "output_tokens": int(tout), "cost": cost, "currency": c.currency,
                     "minutes_at_rpm": calls / c.rpm if c.rpm else None})
    return {"rows": rows, "totals": dict(totals), "assumptions": {"tokens_per_char": tokens_per_char, "output_tokens_per_call": out_tokens,
                                                                   "note": "reasoning models bill hidden reasoning tokens as output; raise --out-tokens for them"}}


def print_estimate(est: dict) -> None:
    print("COST ESTIMATE (no calls made)")
    for r in est["rows"]:
        cost = "price not set (JR_%s_PRICE_IN / _PRICE_OUT)" % r["slot"].upper() if r["cost"] is None else f"{r['cost']:,.2f} {r['currency']}"
        mins = "" if not r["minutes_at_rpm"] else f", about {r['minutes_at_rpm'] / 60:.1f} h at the set request rate"
        print(f"  {r['slot']:<9} {r['model'] or '(model not set)'}: {r['calls']:,} calls, ~{r['input_tokens']:,} in / ~{r['output_tokens']:,} out tokens -> {cost}{mins}")
    for cur, v in est["totals"].items():
        print(f"  total {cur}: {v:,.2f}")
    print(f"  assumptions: {est['assumptions']}")


# ------------------------------------------------------------------ run (checkpointed)


class Store:
    def __init__(self, out: Path):
        self.out, self.lock = out, threading.Lock()
        self.calls, self.fail = out / "calls.jsonl", out / "failures.jsonl"
        self.done: dict[tuple, dict] = {}
        if self.calls.exists():
            for ln in self.calls.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("answer"):                      # a row without a usable answer is never 'done'
                        self.done[(r["judge"], r["version"], r["rep"], r["case_id"])] = r

    def put(self, row: dict) -> bool:
        with self.lock:
            if not row.get("answer"):
                with self.fail.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({**row, "t": time.time()}, ensure_ascii=False) + "\n")
                return False
            self.done[(row["judge"], row["version"], row["rep"], row["case_id"])] = row
            with self.calls.open("a", encoding="utf-8") as f:
                f.write(json.dumps({**row, "t": time.time()}, ensure_ascii=False) + "\n")
            return True


def task_list(sel: dict, cfgs: list[JudgeCfg]) -> list[tuple]:
    return [(c.slot, v, r, it["case_id"]) for c in cfgs for v in VERSIONS for r in range(REPS) for it in sel["items"]]


def run(out: Path, sel: dict, cfgs: list[JudgeCfg], clients: dict, retry_rounds: int = 2, log_every: int = 200, mock: bool = False) -> dict:
    store = Store(out)
    items = {it["case_id"]: it for it in sel["items"]}
    prompts: dict = {}

    def prompt_for(v, cid):
        k = (v, cid)
        if k not in prompts:
            it = items[cid]
            prompts[k] = PROMPTS[v]({"expected_outcome": it["expected_outcome"]}, it["ai"])
        return prompts[k]

    for rnd in range(retry_rounds + 1):
        todo = [t for t in task_list(sel, cfgs) if t not in store.done]
        if not todo:
            break
        if rnd:
            print(f"retry round {rnd}: {len(todo):,} calls not yet done", flush=True)
        by_judge = collections.defaultdict(list)
        for t in todo:
            by_judge[t[0]].append(t)

        def one(t):
            slot, v, rep, cid = t
            cl = clients[slot]
            prompt = prompt_for(v, cid)
            text, usage, err = cl.complete(prompt, tag=f"{v}|{rep}|{cid}") if isinstance(cl, MockClient) else cl.complete(prompt)
            ans = parse_answer(text)
            row = {"judge": slot, "version": v, "rep": rep, "case_id": cid, "answer": ans, "usage": {"in": usage.get("prompt_tokens"), "out": usage.get("completion_tokens")},
                   "error": err or (None if ans else "unusable_answer"), "raw": None if ans else (text or "")[:300]}
            return store.put(row)

        for c in cfgs:
            ts = by_judge.get(c.slot, [])
            if not ts:
                continue
            ok = 0
            with cf.ThreadPoolExecutor(max_workers=1 if mock else c.workers) as pool:
                for i, good in enumerate(pool.map(one, ts), 1):
                    ok += bool(good)
                    if i % log_every == 0:
                        print(f"  {c.slot}: {i:,}/{len(ts):,} attempted, {ok:,} done", flush=True)
            print(f"{c.slot}: {ok:,} of {len(ts):,} calls finished this round", flush=True)
    todo = [t for t in task_list(sel, cfgs) if t not in store.done]
    toks = collections.defaultdict(lambda: [0, 0])
    for r in store.done.values():
        toks[r["judge"]][0] += r["usage"].get("in") or 0
        toks[r["judge"]][1] += r["usage"].get("out") or 0
    summary = {"calls_total": len(task_list(sel, cfgs)), "calls_done": len(store.done), "calls_not_done": len(todo), "tokens": {k: {"in": v[0], "out": v[1]} for k, v in toks.items()}}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


# ------------------------------------------------------------------ offline judge slot (export tasks, run elsewhere, import the replies)


def export_tasks(out: Path, sel: dict, slot: str, versions=VERSIONS, reps: int = REPS) -> list[dict]:
    """Prompts for one judge slot that are not yet done, as runner tasks (scripts/open_model_runner.py): key = slot|version|rep|case_id, the same key the Store uses."""
    store = Store(out)
    tasks = []
    for it in sel["items"]:
        for v in versions:
            prompt = PROMPTS[v]({"expected_outcome": it["expected_outcome"]}, it["ai"])
            for r in range(reps):
                if (slot, v, r, it["case_id"]) not in store.done:
                    tasks.append({"key": f"{slot}|{v}|{r}|{it['case_id']}", "case_id": it["case_id"], "task": f"judge_{v}", "prompt": prompt})
    return tasks


def import_calls(out: Path, slot: str, results_path: Path, model: str | None = None) -> dict:
    """Read a runner output file and store each reply exactly as a live call would be: a usable answer is a finished call, anything else goes to failures.jsonl and is retried."""
    store = Store(out)
    n_ok = n_bad = n_skip = 0
    for ln in results_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        parts = str(r.get("key", "")).split("|", 3)
        if len(parts) != 4 or parts[0] != slot or parts[1] not in VERSIONS or not parts[2].isdigit():
            n_skip += 1
            continue
        _, v, rep, cid = parts
        ans = parse_answer(r.get("text"))
        u = r.get("usage") or {}
        ok = store.put({"judge": slot, "version": v, "rep": int(rep), "case_id": cid, "answer": ans, "usage": {"in": u.get("in"), "out": u.get("out")},
                        "error": None if ans else "unusable_answer", "raw": None if ans else (r.get("text") or "")[:300], "source": "imported_runner_output"})
        n_ok += bool(ok)
        n_bad += not ok
    jp = out / "judges.json"
    doc = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else {"judges": [], "mock": False, "versions": list(VERSIONS), "reps": REPS}
    if not any(j.get("slot") == slot for j in doc["judges"]):
        doc["judges"].append({"slot": slot, "model": model, "base_url_host": f"imported:{results_path.name}", "price_in_per_M": None, "price_out_per_M": None, "currency": "USD", "extra": {}})
        jp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return {"finished": n_ok, "unusable": n_bad, "ignored_other_slots": n_skip}


# ------------------------------------------------------------------ analysis


def load_calls(out: Path) -> dict:
    """(judge, version, case) -> list of answers, ordered by rep; only fully usable calls are ever stored."""
    got: dict = collections.defaultdict(dict)
    p = out / "calls.jsonl"
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("answer"):
                    got[(r["judge"], r["version"], r["case_id"])][r["rep"]] = r["answer"]
    return {k: [v[i] for i in range(REPS) if i in v] for k, v in got.items()}


def flip_table(calls: dict, judges: list[str], fields=FIELDS + ("verdict_code",)) -> dict:
    """Per judge, version and field: a case flips when its REPS reruns do not all agree. Only cases with all REPS usable runs count."""
    res: dict = {}
    for j in judges:
        for v in VERSIONS:
            full = {cid: a for (jj, vv, cid), a in calls.items() if jj == j and vv == v and len(a) == REPS}
            for f in fields:
                k = sum(len({a[f] for a in runs}) > 1 for runs in full.values())
                lo, hi = clopper_pearson(k, len(full))
                res[(j, v, f)] = {"n": len(full), "flips": k, "rate": k / len(full) if full else None, "lo": lo, "hi": hi}
    return res


def modal_answers(calls: dict, judge: str, version: str, field: str) -> dict:
    return {cid: modal([a[field] for a in runs]) for (j, v, cid), runs in calls.items() if j == judge and v == version and len(runs) == REPS}


def fleiss_across_judges(calls: dict, judges: list[str], version: str, field: str) -> dict:
    ms = {j: modal_answers(calls, j, version, field) for j in judges}
    ids = sorted(set.intersection(*[set(m) for m in ms.values()])) if ms else []
    rows = [[ms[j][c] for j in judges] for c in ids]
    rows = [r for r in rows if all(x is not None for x in r)]
    return {"n": len(rows), "kappa": fleiss_kappa(rows) if len(judges) >= 2 else None}


def agree_with(calls: dict, truth: dict, judge: str, version: str, field: str) -> dict:
    """truth: case_id -> {field: label or None}. Cases with no truth label for the field or a tied judge answer are dropped; n is reported."""
    m = modal_answers(calls, judge, version, field)
    pairs = [(m[c], truth[c][field]) for c in m if c in truth and truth[c].get(field) is not None and m[c] is not None]
    k = sum(a == b for a, b in pairs)
    lo, hi = clopper_pearson(k, len(pairs))
    from scripts.paper1_stats import agreement_stats           # Gwet's AC1 and PABAK beside kappa: kappa collapses when one label dominates (here, claimant prevailed)
    ag = agreement_stats(pairs)
    return {"n": len(pairs), "agree": k / len(pairs) if pairs else None, "lo": lo, "hi": hi, "kappa": cohen_kappa(pairs), "ac1": ag.get("gwet_ac1"), "pabak": ag.get("pabak")}


def prompt_sensitivity(calls: dict, judge: str, field: str) -> dict:
    a, b = modal_answers(calls, judge, "A", field), modal_answers(calls, judge, "B", field)
    ids = [c for c in a if c in b and a[c] is not None and b[c] is not None]
    k = sum(a[c] != b[c] for c in ids)
    lo, hi = clopper_pearson(k, len(ids))
    return {"n": len(ids), "differ": k, "rate": k / len(ids) if ids else None, "lo": lo, "hi": hi}


def human_truth(path: Path) -> dict:
    from scripts.judge_human_agreement import read_labels

    return {cid: {"ai": v["ai"], "real": v["real"], "sim": None if v["sim"] is None else ("similar" if v["sim"] else "different"), "verdict": v["verdict"]}
            for cid, v in read_labels(str(path)).items()}


def analyze(out: Path, human: Path | None = None) -> dict:
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    cfg_doc = json.loads((out / "judges.json").read_text(encoding="utf-8")) if (out / "judges.json").exists() else {"judges": []}
    calls = load_calls(out)
    judges = [j["slot"] for j in cfg_doc["judges"]] or sorted({k[0] for k in calls})
    v2 = {it["case_id"]: it["v2"] for it in sel["items"]}
    flips = flip_table(calls, judges)
    res = {"n_selected": sel["n"], "judges": cfg_doc["judges"], "flip": {f"{j}|{v}|{f}": r for (j, v, f), r in flips.items()}, "fleiss": {}, "vs_v2": {}, "sensitivity": {}, "vs_human": None}
    for v in VERSIONS:
        for f in FIELDS:
            res["fleiss"][f"{v}|{f}"] = fleiss_across_judges(calls, judges, v, f)
            for j in judges:
                res["vs_v2"][f"{j}|{v}|{f}"] = agree_with(calls, v2, j, v, f)
    for j in judges:
        for f in FIELDS:
            res["sensitivity"][f"{j}|{f}"] = prompt_sensitivity(calls, j, f)
    if human is not None and Path(human).exists():
        ht = human_truth(human)
        res["vs_human"] = {"n_labelled": len(ht), **{f"{j}|{v}|{f}": agree_with(calls, ht, j, v, f) for j in judges for v in VERSIONS for f in FIELDS}}
    res["v2_flip_rate"] = {"ai": 0.0, "sim": 0.0, "verdict": 0.0, "note": "code: deterministic given the stored prediction and label (zero by construction; tests/test_scoring_v2.py)"}
    return res


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def write_report(res: dict, path: Path) -> None:
    judges = [j["slot"] if isinstance(j, dict) else j for j in res["judges"]] or sorted({k.split("|")[0] for k in res["flip"]})
    L = ["# Multi-judge reliability (prepared tool output; numbers exist only after a real run)", "", f"Cases selected: {res['n_selected']}. Flip = the three reruns of one case do not all agree. Intervals are exact Clopper-Pearson 95%.", ""]
    for v in VERSIONS:
        L += [f"## Flip rate, prompt version {v}", "", "| judge | " + " | ".join(FIELD_LABEL[f] for f in FIELDS) + " | verdict recomputed from judge's own fields | n |", "|---|" + "---|" * (len(FIELDS) + 2)]
        for j in judges:
            cells, n = [], 0
            for f in FIELDS + ("verdict_code",):
                r = res["flip"][f"{j}|{v}|{f}"]
                n = r["n"]
                cells.append(f"{_pct(r['rate'])} ({_pct(r['lo'])} to {_pct(r['hi'])})" if r["n"] else "n/a")
            L.append(f"| {j} | " + " | ".join(cells) + f" | {n} |")
        L.append("")
    L += ["## Agreement between judges (Fleiss' kappa on each judge's modal answer)", "", "| version | " + " | ".join(FIELD_LABEL[f] for f in FIELDS) + " |", "|---|" + "---|" * len(FIELDS)]
    for v in VERSIONS:
        L.append(f"| {v} | " + " | ".join("n/a" if res["fleiss"][f"{v}|{f}"]["kappa"] is None else f"{res['fleiss'][f'{v}|{f}']['kappa']:.2f} (n={res['fleiss'][f'{v}|{f}']['n']})" for f in FIELDS) + " |")
    L += ["", "## Agreement with code-based scoring v2 (modal answer; v2 flips 0 by construction)", "", "| judge | version | " + " | ".join(FIELD_LABEL[f] for f in FIELDS) + " |", "|---|---|" + "---|" * len(FIELDS)]
    for j in judges:
        for v in VERSIONS:
            L.append(f"| {j} | {v} | " + " | ".join("n/a" if res["vs_v2"][f"{j}|{v}|{f}"]["agree"] is None else f"{_pct(res['vs_v2'][f'{j}|{v}|{f}']['agree'])} (kappa {res['vs_v2'][f'{j}|{v}|{f}']['kappa']:.2f}, n={res['vs_v2'][f'{j}|{v}|{f}']['n']})"
                                                           if res["vs_v2"][f"{j}|{v}|{f}"]["kappa"] is not None else f"{_pct(res['vs_v2'][f'{j}|{v}|{f}']['agree'])} (n={res['vs_v2'][f'{j}|{v}|{f}']['n']})" for f in FIELDS) + " |")
    L += ["", "## Prompt sensitivity (share of cases whose modal answer differs between wording A and B)", "", "| judge | " + " | ".join(FIELD_LABEL[f] for f in FIELDS) + " |", "|---|" + "---|" * len(FIELDS)]
    for j in judges:
        L.append(f"| {j} | " + " | ".join(f"{_pct(res['sensitivity'][f'{j}|{f}']['rate'])} ({_pct(res['sensitivity'][f'{j}|{f}']['lo'])} to {_pct(res['sensitivity'][f'{j}|{f}']['hi'])})" for f in FIELDS) + " |")
    L += ["", "## Agreement with human labels", ""]
    if not res.get("vs_human"):
        L.append("No human labels supplied yet (`--human annotation/<labels>.csv`).")
    else:
        L += [f"Labelled cases: {res['vs_human']['n_labelled']}.", "", "| judge | version | " + " | ".join(FIELD_LABEL[f] for f in FIELDS) + " |", "|---|---|" + "---|" * len(FIELDS)]
        for j in judges:
            for v in VERSIONS:
                L.append(f"| {j} | {v} | " + " | ".join("n/a" if res["vs_human"][f"{j}|{v}|{f}"]["agree"] is None else f"{_pct(res['vs_human'][f'{j}|{v}|{f}']['agree'])} (n={res['vs_human'][f'{j}|{v}|{f}']['n']})" for f in FIELDS) + " |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def figure(res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    judges = [j["slot"] if isinstance(j, dict) else j for j in res["judges"]] or sorted({k.split("|")[0] for k in res["flip"]})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    w = 0.8 / max(1, len(judges))
    colors = ["#1f4e79", "#c07a00", "#4d7c3a", "#8a3b6e"]
    for ax, v in zip(axes, VERSIONS):
        for i, j in enumerate(judges):
            xs, ys, lo, hi = [], [], [], []
            for k, f in enumerate(FIELDS):
                r = res["flip"][f"{j}|{v}|{f}"]
                if r["rate"] is None:
                    continue
                xs.append(k + (i - (len(judges) - 1) / 2) * w)
                ys.append(100 * r["rate"])
                lo.append(100 * (r["rate"] - r["lo"]))
                hi.append(100 * (r["hi"] - r["rate"]))
            ax.bar(xs, ys, w * 0.92, yerr=[lo, hi], capsize=2, color=colors[i % len(colors)], label=j, error_kw={"lw": 0.8})
        ax.set_xticks(range(len(FIELDS)))
        ax.set_xticklabels([FIELD_LABEL[f].replace(" ", "\n") for f in FIELDS], fontsize=7)
        ax.set_title(f"Prompt {v}" + (" (original)" if v == "A" else " (reworded)"), fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("cases whose 3 reruns disagree (%)", fontsize=7)
    axes[1].legend(fontsize=6.5, frameon=False, title="judge", title_fontsize=7)
    fig.text(0.5, -0.02, "Code-based scoring v2 flips 0% on AI winner, relief and verdict by construction. Bars: exact 95% intervals.", ha="center", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ cli


def _load_outcomes(path: Path) -> dict[str, str]:
    recs = json.loads(path.read_text(encoding="utf-8"))
    recs = recs.values() if isinstance(recs, dict) else recs
    return {r["case_id"]: r["expected_outcome"] for r in recs if isinstance(r, dict) and r.get("case_id") and r.get("expected_outcome")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--predictions", required=True)
    s.add_argument("--cases", required=True, help="JSON list of case records with case_id and expected_outcome (real outcome text)")
    s.add_argument("--system", default="llm_zero_shot")
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--manifest", help="split manifest (dev_ids / test_ids); any test id in the predictions aborts")
    s.add_argument("--out", required=True)
    x = sub.add_parser("export-tasks", help="write the not-yet-done prompts of one judge slot as runner tasks (no calls)")
    x.add_argument("--out", required=True)
    x.add_argument("--slot", required=True)
    x.add_argument("--to", help="output file (default: <out>/judge_tasks_<slot>_<hash>.jsonl)")
    i = sub.add_parser("import-calls", help="store the replies from open_model_runner.py output as that slot's calls (resumable, failures stay failures)")
    i.add_argument("--out", required=True)
    i.add_argument("--slot", required=True)
    i.add_argument("--results", required=True)
    i.add_argument("--model", help="model name to record in judges.json")
    for name in ("estimate", "run", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        if name in ("estimate", "run"):
            p.add_argument("--tokens-per-char", type=float, default=EST_TOKENS_PER_CHAR)
            p.add_argument("--out-tokens", type=int, default=EST_OUT_TOKENS)
        if name == "run":
            p.add_argument("--yes", action="store_true", help="required for real (paid) calls, after reading the estimate")
            p.add_argument("--mock", action="store_true", help="offline mock judges; no network, no keys")
            p.add_argument("--retry-rounds", type=int, default=2)
        if name == "analyze":
            p.add_argument("--human", help="human label CSV from annotation/ (judge_human_agreement sheet format)")
    a = ap.parse_args(argv)
    out = Path(a.out)

    if a.cmd == "select":
        doc = json.loads(Path(a.predictions).read_text(encoding="utf-8"))
        test_ids = set(json.loads(Path(a.manifest).read_text(encoding="utf-8")).get("test_ids", [])) if a.manifest else None
        sel = select_cases(doc, _load_outcomes(Path(a.cases)), a.system, a.n, a.seed, test_ids)
        out.mkdir(parents=True, exist_ok=True)
        (out / "selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"selected {sel['n']} of {sel['pool']} eligible cases (system {sel['system']}, seed {sel['seed']}); strata: {sel['stratum_allocated']}")
        return 0

    if a.cmd == "import-calls":
        print(json.dumps(import_calls(out, a.slot, Path(a.results), a.model)))
        return 0
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    if a.cmd == "export-tasks":
        tasks = export_tasks(out, sel, a.slot)
        body = "\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + ("\n" if tasks else "")
        path = Path(a.to) if a.to else out / f"judge_tasks_{a.slot}_{hashlib.sha256(body.encode()).hexdigest()[:8]}.jsonl"
        path.write_text(body, encoding="utf-8")
        print(f"wrote {len(tasks):,} tasks for slot {a.slot} -> {path} (nothing was called)")
        return 0
    cfgs = judges_from_env()
    if a.cmd == "estimate":
        print_estimate(estimate(sel, cfgs, a.tokens_per_char, a.out_tokens))
        return 0
    if a.cmd == "run":
        mock = a.mock
        if mock:
            cfgs = [JudgeCfg(s) for s in ("mock1", "mock2", "mock3")]
            clients = {c.slot: MockClient(c, noise=0.05 + 0.04 * i, seed=i) for i, c in enumerate(cfgs)}
        else:
            bad = {c.slot: c.missing() for c in cfgs if c.missing()}
            if bad:
                print("missing environment variables (nothing was called):", json.dumps(bad))
                return 2
            clients = {c.slot: Client(c) for c in cfgs}
        est = estimate(sel, cfgs, a.tokens_per_char, a.out_tokens)
        print_estimate(est)
        if not mock and not a.yes:
            print("stopping: re-run with --yes to make these paid calls")
            return 3
        out.mkdir(parents=True, exist_ok=True)
        (out / "judges.json").write_text(json.dumps({"judges": [c.public() for c in cfgs], "mock": mock, "versions": list(VERSIONS), "reps": REPS}, indent=1), encoding="utf-8")
        summary = run(out, sel, cfgs, clients, a.retry_rounds, mock=mock)
        print(json.dumps(summary))
        return 0 if summary["calls_not_done"] == 0 else 4
    if a.cmd == "analyze":
        res = analyze(out, Path(a.human) if a.human else None)
        (out / "analysis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        write_report(res, out / "REPORT.md")
        figure(res, out / "flip_rate_by_judge_field.png")
        print(f"wrote {out / 'analysis.json'}, REPORT.md, flip_rate_by_judge_field.png")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
