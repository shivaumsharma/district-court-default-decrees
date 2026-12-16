"""Paper-1 SECOND district dev run: extractive inputs, five conditions (registered 13 Nov 2026 in docs/paper/PREREGISTRATION.md, changelog).

Conditions (one checkpointed system each, same Checkpoint / retry / ledger machinery as scripts/paper1_district_dev.py):
  x_zs                 plain zero-shot, no retrieval, extractive prompt
  x_zsr                zero-shot + the top-5 retrieved precedents (keyword method, dev precedents, sibling exclusions; query = the extractive text)
  x_zsr_neutral        x_zsr with the neutral prompt (no "or the claim fails" asymmetry, no consumer framing in the system prompt). Robustness only; x_zsr stays primary
  x_zsr_at_filing      x_zsr with every procedural-status cue sentence masked in the extract (procedural_cue_probe.mask_text) and no appearance line
  x_pipeline_gate_off  the staged pipeline with the safety gate switched off at pre+post (paper1_gate_off.make_gate_wrapper); extract as the description,
                       NO judgment-derived signals (placeholder evidence, generic defence; the appearance flag still enters through DIGINYAYA_APPEARANCE_PATH)

Extractive prompt (zero-shot conditions): the extract (capped), the claim amount, and the appearance flag only. The respondent-position summary and the
evidence count of the first run are dropped (they were written from the full judgment). Cap: CAP_CHARS = 24,000 characters: the first HEAD_CHARS (16,000:
plaint, written statement, issues) + an omission marker + the last TAIL_CHARS (8,000) of the extract.

Population: every contested winner-task case (decreed or dismissed under ending-tag rule v1 OR v2, so either registered label rule can be analysed) with an
extractive input, plus a fixed-seed random EXPARTE_SAMPLE (2,000) of the ex parte decreed cases (v1 and v2 agree) with an extractive input. Each case carries
its inclusion probability; pooled numbers use inverse-probability weights (contested 1, ex parte N_eligible / 2,000), computed at analysis time.

  python -m scripts.paper1_second_run                        plan + offline cost/time estimate (default; no API call)
  python -m scripts.paper1_second_run --smoke 10             offline smoke test on 10 cases: zero-shot conditions with a stub LLM, pipeline on the scripted engine; no API call
  python -m scripts.paper1_second_run --go [--conditions ...] the real run (Sarvam API): only when the author says go
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, ".")
from scripts import paper1_district_dev as dd  # noqa: E402

DATA = dd.DATA
OUT = DATA / "paper1" / "second_run"
EXTRACTIVE = DATA / "paper1" / "extractive" / "extractive_inputs.jsonl"
CONDITIONS = ["x_zs", "x_zsr", "x_zsr_neutral", "x_zsr_at_filing", "x_pipeline_gate_off"]
# DESCRIPTION-input conditions (prereg 16 Nov 2026): the first run's prompts and inputs on the registered case set
D_CONDITIONS = ["d_zs", "d_zsr_at_filing", "d_pipeline_gate_off"]
P_CONDITIONS = ["p_zs", "p_zsr", "p_zsr_at_filing"]   # prereg 20 Nov item (a): the description prompts plus a claimant_win_probability field
CAP_CHARS, HEAD_CHARS, TAIL_CHARS = 24_000, 16_000, 8_000
OMISSION = "\n[... middle of the extract omitted to fit the length cap ...]\n"
EXPARTE_SAMPLE = 2_000
SALT = os.environ.get("PROJ_SPLIT_SALT", "WITHHELD-set-PROJ_SPLIT_SALT")  # real value withheld
CONTESTED = ("decreed", "dismissed")
TAG_WINNER = {"ex_parte_decreed": True, "decreed": True, "dismissed": False}

# throughput and token figures measured on the first district run (12 Nov 2026), used only by the estimate
CHARS_PER_TOKEN = 3.93            # characters per metered Sarvam prompt token (zero-shot + retrieval prompts, 300-case sample)
ZS_OUT_TOKENS = 49                 # mean completion tokens per zero-shot call
ZS_CALLS_PER_MIN = (60, 84)        # 84 measured at ~900-token prompts with 5 workers; 60 assumed for ~3,000-token prompts
PIPE_CASES_PER_MIN = (20, 25)      # 23-25 measured with 5 workers
PIPE_BASE_IN, PIPE_BASE_OUT = 2_207, 233      # measured tokens per case in the first run (descriptions)
PRICE_IN, PRICE_OUT = 15.0, 60.0   # Rs per million tokens excl. GST (sarvam-105b)


# ---------------- inputs ----------------
def cap_text(text: str) -> tuple[str, bool]:
    """The registered cap: unchanged when <= CAP_CHARS, else the first HEAD_CHARS + omission marker + the last TAIL_CHARS."""
    if len(text) <= CAP_CHARS:
        return text, False
    return text[:HEAD_CHARS].rstrip() + OMISSION + text[-TAIL_CHARS:].lstrip(), True


def system_prompt(neutral: bool) -> str:
    """The first run's system prompt; the neutral variant removes only the consumer framing."""
    from app.prompts.system import SYSTEM_PROMPT

    if not neutral:
        return SYSTEM_PROMPT
    out = SYSTEM_PROMPT.replace("Indian civil and consumer dispute resolution.", "Indian civil dispute resolution.")
    assert out != SYSTEM_PROMPT, "the consumer-framing sentence was not found in SYSTEM_PROMPT"
    return out


def appearance_line(flag) -> str:
    if flag is False:
        return "\nRESPONDENT: did not appear and filed no defence."
    if flag is True:
        return "\nRESPONDENT: appeared and contested the claim."
    return ""


def x_prompt(text: str, amount: float, flag, precedents: list[dict] | None = None, neutral: bool = False) -> str:
    prec = ""
    if precedents:
        lines = [f"- {p['title']} ({p['year']}): {p['summary']} Outcome: {p['outcome']}; relief ratio {p['relief_amount_ratio']}." for p in precedents]
        prec = "\n\nSIMILAR DECIDED CASES (retrieved):\n" + "\n".join(lines)
    if neutral:
        rule = ('"claimant_prevails" is true if the court should rule for the claimant (whoever brought the claim), and false if it should rule for the respondent.\n\n')
    else:
        rule = ('"claimant_prevails" is true if the claimant (whoever brought the claim) should get real relief, false if the respondent prevails or the claim fails.\n\n')
    return ("You are deciding an Indian civil dispute from the case record below. Decide who prevails and the relief. "
            'Return JSON only: {"claimant_prevails": <true|false>, "relief_amount": <number in rupees or null>, "reason": "<=25 words"}. ' + rule +
            "CASE RECORD (verbatim extract of the judgment: pleadings, issues and evidence; the court's discussion and decision are removed):\n"
            f"{text}\n\nCLAIM AMOUNT: Rs. {amount:,.0f}" + appearance_line(flag) + prec)


def x_case(case: dict, rec: dict, at_filing: bool = False) -> dict:
    """The model-facing case for the second run: description = the capped extract (cues masked for at-filing), no judgment-derived signals."""
    from scripts.procedural_cue_probe import mask_text
    from scripts.run_real_judgment_eval import _infer_claim_amount

    amount = case.get("_x_amount") or _infer_claim_amount(case)        # the FIRST run's claim amount (description / extracted claim / default), computed on the original case
    text, capped = cap_text(rec["text"])
    removed = []
    if at_filing:
        text, removed = mask_text(text)
    c = copy.deepcopy(case)
    c["case_description"] = text
    c["signals"] = None
    c["_x_amount"] = amount
    c["_x"] ={"capped": capped, "chars": len(text), "masked_sentences": len(removed), "method": rec.get("method"), "at_filing": at_filing}
    if at_filing:
        c["respondent_appeared"] = None
    return c


def amount_of(xc: dict) -> float:
    """The claim amount the first run used for this case (stored by x_case). The extract's own first figure is often a court fee or an exhibit number."""
    return xc["_x_amount"]


def patch_claim_amount() -> None:
    """Make the pipeline (_build_ctx -> _infer_claim_amount) use the same first-run claim amount as the zero-shot prompt, inside this process only;
    scripts/run_real_judgment_eval.py itself is not edited (it is part of the first run's pinned code)."""
    from scripts import run_real_judgment_eval as rre

    if getattr(rre._infer_claim_amount, "_second_run", False):
        return
    orig = rre._infer_claim_amount

    def wrapped(case):
        if isinstance(case, dict) and case.get("_x_amount"):
            return float(case["_x_amount"])
        return orig(case)
    wrapped._second_run = True
    rre._infer_claim_amount = wrapped


def retrieve(xc: dict) -> list[dict]:
    from scripts.paper1_hc_dev import retrieve_for

    return retrieve_for(xc)


def build_prompt(condition: str, xc: dict, precedents=None) -> tuple[str, str]:
    """(prompt, system) for a zero-shot condition."""
    neutral = condition == "x_zsr_neutral"
    flag = None if condition == "x_zsr_at_filing" else xc.get("respondent_appeared")
    return x_prompt(xc["case_description"], amount_of(xc), flag, precedents, neutral), system_prompt(neutral)


def zs_decide(condition: str, xc: dict, generate_json, attempts: int = 3, wait: float = 35.0) -> dict | None:
    from scripts import eval_models

    prec = retrieve(xc) if condition != "x_zs" else None
    prompt, system = build_prompt(condition, xc, prec)
    for a in range(attempts):
        got = generate_json(prompt, system=system, max_tokens=2000, temperature=0.0, model=eval_models.pipeline_model())
        if isinstance(got, dict) and isinstance(got.get("claimant_prevails"), bool):
            return {"claimant_prevailed_ai": got["claimant_prevails"], "relief_amount": got.get("relief_amount"), "reason": got.get("reason")}
        if a < attempts - 1:
            time.sleep(wait)
    return None


# ---------------- population ----------------
def stable_rank(case_id: str, salt: str = SALT) -> str:
    return hashlib.sha256(f"{salt}|{case_id}".encode()).hexdigest()


def build_population(cases: list[dict], extractive: dict[str, dict], tag_v2: dict[str, str], n_exparte: int = EXPARTE_SAMPLE, salt: str = SALT) -> tuple[list[dict], dict]:
    """cases: dev cases with source.disposal (v1 tag). tag_v2: case_id -> v2 tag. Returns (run cases with inclusion_prob, manifest)."""
    has_x = lambda cid: bool((extractive.get(cid) or {}).get("text"))  # noqa: E731
    v1 = {c["case_id"]: (c.get("source") or {}).get("disposal") for c in cases}
    contested = [c for c in cases if v1[c["case_id"]] in CONTESTED or tag_v2.get(c["case_id"]) in CONTESTED]
    pool = [c for c in cases if v1[c["case_id"]] == "ex_parte_decreed" and tag_v2.get(c["case_id"], "ex_parte_decreed") == "ex_parte_decreed"]
    con_x = [c for c in contested if has_x(c["case_id"])]
    pool_x = [c for c in pool if has_x(c["case_id"])]
    sample = sorted(pool_x, key=lambda c: stable_rank(c["case_id"], salt))[:n_exparte]
    p_ex = len(sample) / len(pool_x) if pool_x else 0.0
    run = []
    for c in con_x:
        run.append({**c, "stratum": "contested", "inclusion_prob": 1.0, "ending_v1": v1[c["case_id"]], "ending_v2": tag_v2.get(c["case_id"])})
    for c in sample:
        run.append({**c, "stratum": "ex_parte", "inclusion_prob": p_ex, "ending_v1": v1[c["case_id"]], "ending_v2": tag_v2.get(c["case_id"])})
    run.sort(key=lambda c: c["case_id"])
    for c in run:
        c["y_v1"] = TAG_WINNER.get(c["ending_v1"])
        c["y_v2"] = TAG_WINNER.get(c["ending_v2"])
    man = {"salt": salt, "contested_v1_or_v2": len(contested), "contested_with_extract": len(con_x), "contested_without_extract": len(contested) - len(con_x),
           "contested_v1_only": sum(1 for c in contested if tag_v2.get(c["case_id"]) not in CONTESTED), "contested_v2_only": sum(1 for c in contested if v1[c["case_id"]] not in CONTESTED),
           "ex_parte_pool": len(pool), "ex_parte_pool_with_extract": len(pool_x), "ex_parte_sampled": len(sample), "ex_parte_inclusion_prob": p_ex,
           "ex_parte_ipw_weight": (1 / p_ex) if p_ex else None, "run_cases": len(run)}
    return run, man


def ipw_accuracy(rows: list[tuple[bool, bool | None, float]]) -> float | None:
    """rows: (y, prediction or None, inclusion_prob). Weighted share correct, abstention = wrong."""
    w = [(1 / p, (pred is not None and pred == y)) for y, pred, p in rows if p > 0]
    tot = sum(x for x, _ in w)
    return sum(x for x, ok in w if ok) / tot if tot else None


# ---------------- loading ----------------
def load_extractive(path: Path = EXTRACTIVE) -> dict[str, dict]:
    return {r["case_id"]: r for r in (json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())}


def load_everything(extractive_path: Path):
    from scripts import input_quality as iq
    from scripts.tag_rule_v2 import classify_disposal_v2

    cases = dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")
    tag_v2 = {c["case_id"]: classify_disposal_v2(iq.doc_text(c)) for c in cases}
    ext = load_extractive(extractive_path)
    run, man = build_population(cases, ext, tag_v2)
    dd.add_appearance(run)
    return run, ext, man


# ---------------- estimate ----------------
def estimate(run: list[dict], ext: dict, conditions: list[str], prec_chars: float, pipe_text_calls: tuple[int, int]) -> dict:
    sys_chars = len(system_prompt(False))
    rows = {}
    xs = [x_case(c, ext[c["case_id"]]) for c in run]
    base = [len(x_prompt(x["case_description"], amount_of(x), x.get("respondent_appeared"))) + sys_chars for x in xs]
    capped = sum(x["_x"]["capped"] for x in xs)
    for cond in conditions:
        if cond == "x_pipeline_gate_off":
            extra = [x["_x"]["chars"] / CHARS_PER_TOKEN for x in xs]
            lo = sum((PIPE_BASE_IN + pipe_text_calls[0] * e) * PRICE_IN + PIPE_BASE_OUT * PRICE_OUT for e in extra) / 1e6
            hi = sum((PIPE_BASE_IN + pipe_text_calls[1] * e) * PRICE_IN + PIPE_BASE_OUT * PRICE_OUT for e in extra) / 1e6
            hrs = (len(run) / PIPE_CASES_PER_MIN[1] / 60, len(run) / PIPE_CASES_PER_MIN[0] / 60)
        else:
            chars = [b + (prec_chars if cond != "x_zs" else 0) for b in base]
            cost = sum((ch / CHARS_PER_TOKEN) * PRICE_IN + ZS_OUT_TOKENS * PRICE_OUT for ch in chars) / 1e6
            lo, hi = cost * 0.95, cost * 1.10            # +/- for retries and tokenizer spread
            hrs = (len(run) / ZS_CALLS_PER_MIN[1] / 60, len(run) / ZS_CALLS_PER_MIN[0] / 60)
        rows[cond] = {"cost_inr_excl_gst": [round(lo), round(hi)], "hours": [round(hrs[0], 1), round(hrs[1], 1)]}
    tot = [sum(r["cost_inr_excl_gst"][i] for r in rows.values()) for i in (0, 1)]
    hrs = [round(sum(r["hours"][i] for r in rows.values()), 1) for i in (0, 1)]
    return {"cases": len(run), "capped_inputs": capped, "mean_extract_chars": round(statistics.mean(x["_x"]["chars"] for x in xs)), "per_condition": rows,
            "total_cost_inr_excl_gst": tot, "total_cost_inr_incl_18pct_gst": [round(t * 1.18) for t in tot], "total_hours_5_workers": hrs}


def measure_pipeline_calls(run: list[dict], ext: dict, n: int = 20) -> dict:
    """Offline: run the pipeline on n cases with a RECORDING stub provider (returns nothing, so each stage falls back to the scripted engine; no network),
    and count the LLM calls per case and how many of them carry the case text. Used only to size the pipeline estimate."""
    import app.llm as llm_pkg
    from scripts import judge_real_outcomes as j

    calls: list[dict] = []
    cur = {"text": None}

    def rec(prompt, **kw):
        calls.append({"case": cur["id"], "chars": len(prompt) + len(kw.get("system") or ""), "has_text": cur["text"][:80] in prompt})

    def rec_json(prompt, **kw):
        rec(prompt, **kw)
        return None

    def rec_text(prompt, **kw):
        rec(prompt, **kw)
        return ""

    from app.core import safety_gate
    from scripts.paper1_gate_off import make_gate_wrapper

    saved = (llm_pkg.generate_json, llm_pkg.generate, safety_gate.check_escalation)
    llm_pkg.generate_json, llm_pkg.generate = rec_json, rec_text
    safety_gate.check_escalation = make_gate_wrapper(saved[2], {"pre", "post"}, {}, threading.Lock())     # sized as it will run: gate off
    try:
        for c in run[:n]:
            xc = x_case(c, ext[c["case_id"]])
            cur.update(id=c["case_id"], text=xc["case_description"])
            try:
                j.run_and_capture(xc, live_llm=True)
            except Exception as e:  # noqa: BLE001
                calls.append({"case": c["case_id"], "error": repr(e)[:120]})
    finally:
        llm_pkg.generate_json, llm_pkg.generate, safety_gate.check_escalation = saved
    per = {}
    for cl in calls:
        if "chars" in cl:
            p = per.setdefault(cl["case"], [0, 0])
            p[0] += 1
            p[1] += cl["has_text"]
    vals = list(per.values()) or [[0, 0]]
    return {"cases": len(per), "calls_per_case": statistics.mean(v[0] for v in vals), "text_calls_per_case": statistics.mean(v[1] for v in vals),
            "text_calls_max": max(v[1] for v in vals), "errors": [c for c in calls if "error" in c][:3]}


# ---------------- run ----------------
def setup_retrieval() -> None:
    os.environ["DIGINYAYA_EXTRA_PRECEDENTS"] = str((DATA / "dev_precedents.json").resolve())
    os.environ["DIGINYAYA_RETRIEVAL"] = "keyword"
    os.environ.setdefault("DIGINYAYA_APPEARANCE_PATH", str(DATA / "respondent_appearance.json"))
    from app import rag

    sib, err = dd.load_sibling_exclusions(DATA / "sibling_exclusions.json", DATA / "dev_precedents.json", DATA / "heldout_manifest_all.json")
    if err:
        raise SystemExit(f"Refusing: {err}")
    if dd.dev_precedents_outside_dev(DATA / "dev_precedents.json", DATA / "heldout_manifest_all.json"):
        raise SystemExit("Refusing: dev precedents sourced outside the dev split")
    rag.set_sibling_exclusions(sib)
    patch_claim_amount()


def d_decide(case: dict, with_retrieval: bool, at_filing: bool, generate_json, attempts: int = 3, wait: float = 35.0) -> dict | None:
    """Description input, exactly the first run's single-call prompt (paper1_hc_dev.decision_prompt + llm.SYSTEM_PROMPT); at filing = mask_case first."""
    from app.prompts.system import SYSTEM_PROMPT
    from scripts import eval_models
    from scripts.paper1_hc_dev import decision_prompt, retrieve_for
    from scripts.procedural_cue_probe import mask_case

    c = mask_case(case) if at_filing else case
    prompt = decision_prompt(c, retrieve_for(c) if with_retrieval else None)
    for a in range(attempts):
        got = generate_json(prompt, system=SYSTEM_PROMPT, max_tokens=2000, temperature=0.0, model=eval_models.pipeline_model())
        if isinstance(got, dict) and isinstance(got.get("claimant_prevails"), bool):
            return {"claimant_prevailed_ai": got["claimant_prevails"], "relief_amount": got.get("relief_amount"), "reason": got.get("reason")}
        if a < attempts - 1:
            time.sleep(wait)
    return None


PROB_SPEC = '"claimant_win_probability": <number from 0 to 1: your probability that the claimant prevails>, "reason": "<=25 words"}'


def p_prompt(prompt: str) -> str:
    """The description decision prompt with one added JSON field (prereg 20 Nov item a)."""
    old = '"reason": "<=25 words"}'
    assert prompt.count(old) == 1, "decision prompt changed: the probability field cannot be inserted"
    return prompt.replace(old, PROB_SPEC)


def p_decide(case: dict, with_retrieval: bool, at_filing: bool, generate_json, attempts: int = 3, wait: float = 35.0) -> dict | None:
    """As d_decide, plus a probability; an answer without a valid boolean AND a probability in [0, 1] is a failure."""
    from app.prompts.system import SYSTEM_PROMPT
    from scripts import eval_models
    from scripts.paper1_hc_dev import decision_prompt, retrieve_for
    from scripts.procedural_cue_probe import mask_case

    c = mask_case(case) if at_filing else case
    prompt = p_prompt(decision_prompt(c, retrieve_for(c) if with_retrieval else None))
    for a in range(attempts):
        got = generate_json(prompt, system=SYSTEM_PROMPT, max_tokens=2000, temperature=0.0, model=eval_models.pipeline_model())
        pr = got.get("claimant_win_probability") if isinstance(got, dict) else None
        try:
            pr = float(pr)
        except (TypeError, ValueError):
            pr = None
        if isinstance(got, dict) and isinstance(got.get("claimant_prevails"), bool) and pr is not None and 0.0 <= pr <= 1.0:
            return {"claimant_prevailed_ai": got["claimant_prevails"], "claimant_win_probability": pr, "relief_amount": got.get("relief_amount"), "reason": got.get("reason")}
        if a < attempts - 1:
            time.sleep(wait)
    return None


def condition_fn(cond: str, ext: dict, generate_json, live: bool):
    from scripts.paper1_hc_dev import pipeline_decide

    if cond == "d_zs":
        return lambda c: d_decide(c, False, False, generate_json)
    if cond == "d_zsr_at_filing":
        return lambda c: d_decide(c, True, True, generate_json)
    if cond in P_CONDITIONS:
        return lambda c: p_decide(c, cond != "p_zs", cond == "p_zsr_at_filing", generate_json)
    if cond == "d_pipeline_gate_off":
        return lambda c: pipeline_decide(c, live, False)
    if cond == "x_pipeline_gate_off":
        return lambda c: pipeline_decide(x_case(c, ext[c["case_id"]]), live, False)
    return lambda c: zs_decide(cond, x_case(c, ext[c["case_id"]], at_filing=cond == "x_zsr_at_filing"), generate_json)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extractive", default=str(EXTRACTIVE))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS + D_CONDITIONS + P_CONDITIONS)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--smoke", type=int, default=0, help="offline smoke test on N cases (stub LLM for zero-shot, scripted engine for the pipeline); no API call")
    ap.add_argument("--go", action="store_true", help="the real run (Sarvam API)")
    a = ap.parse_args()
    if a.go and a.smoke:
        print("--go and --smoke are exclusive")
        return 2
    stamp = None
    if a.go:
        from scripts import eval_models

        os.environ["DIGINYAYA_LLM_PROVIDER"] = "sarvam"            # never "auto": with Ollama running locally, auto could pick it
        stamp = eval_models.pin(use_llm=True)                     # same pinning as the first run, before app.llm is imported
        from app.llm import client as _llm

        if "sarvam" not in _llm.provider_name().lower():
            print(f"Refusing: provider is {_llm.provider_name()}, not sarvam")
            return 2
        print(f"models: {stamp}", flush=True)
    else:
        os.environ.pop("SARVAM_API_KEY", None)
        os.environ["DIGINYAYA_LLM_PROVIDER"] = "mock"
    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / f"diginyaya_paper1_second_run{'_smoke' if a.smoke else ''}.db")
    setup_retrieval()
    from app import db

    db.init_db()
    run, ext, man = load_everything(Path(a.extractive))
    print(json.dumps({"population": man}, indent=1))
    if not a.go and not a.smoke:
        sample = run[:: max(1, len(run) // 200)][:200]
        prec = statistics.mean(len(x_prompt("", 0, None, retrieve(x_case(c, ext[c["case_id"]])))) - len(x_prompt("", 0, None)) for c in sample)
        pc = measure_pipeline_calls(run[:: max(1, len(run) // 20)], ext, 20)
        print(json.dumps({"pipeline_calls_offline": pc, "retrieval_block_chars_mean": round(prec)}, indent=1))
        lo_k = max(1, int(pc["text_calls_per_case"]))
        est = estimate(run, ext, a.conditions, prec, (lo_k, max(lo_k, pc["text_calls_max"])))
        print(json.dumps({"estimate": est}, indent=1))
        print("DRY RUN: nothing was called. --smoke N for the offline smoke test, --go for the real run.")
        return 0
    out = Path(a.out if not a.smoke else str(Path(a.out).with_name(Path(a.out).name + "_smoke")))
    out.mkdir(parents=True, exist_ok=True)
    from app import llm
    from app.core import safety_gate
    from scripts.paper1_gate_off import make_gate_wrapper

    if a.smoke:
        con = [c for c in run if c["stratum"] == "contested"][: a.smoke // 2 + a.smoke % 2]
        exs = [c for c in run if c["stratum"] == "ex_parte"][: a.smoke // 2]
        run = con + exs
        prompts: list[dict] = []

        def stub(prompt, **kw):
            prompts.append({"prompt": prompt, "system": kw.get("system")})
            return {"claimant_prevails": "RESPONDENT: did not appear" in prompt, "relief_amount": None, "claimant_win_probability": 0.7, "reason": "stub"}
        gen = stub
    else:
        gen = llm.generate_json
    ck = dd.Checkpoint(out / "checkpoint.jsonl")
    record: dict = {}
    usage = {}
    for cond in a.conditions:
        if cond.endswith("pipeline_gate_off"):
            original = safety_gate.check_escalation
            safety_gate.check_escalation = make_gate_wrapper(original, {"pre", "post"}, record, threading.Lock())
        os.environ["DIGINYAYA_USE_LLM"] = "1" if a.go else "0"
        usage[cond] = dd.run_system(cond, run, condition_fn(cond, ext, gen, a.go), ck, a.workers, llm, log_every=100 if a.go else 5,
                                    retry_rounds=3 if a.go else 0)
        if cond.endswith("pipeline_gate_off"):
            safety_gate.check_escalation = original
        print(f"{cond}: {usage[cond]['counts']}", flush=True)
    (out / "gate_off_triggers.json").write_text(json.dumps(record), encoding="utf-8")
    meta = [{"case_id": c["case_id"], "stratum": c["stratum"], "inclusion_prob": c["inclusion_prob"], "ending_v1": c["ending_v1"], "ending_v2": c["ending_v2"],
             "y_v1": c["y_v1"], "y_v2": c["y_v2"], "respondent_appeared": c.get("respondent_appeared"), "category": c.get("category"),
             "extract_method": ext[c["case_id"]].get("method"), "capped": len(ext[c["case_id"]]["text"]) > CAP_CHARS} for c in run]
    preds = {cond: [ck.get(cond, c["case_id"]) or {"failed": True} for c in run] for cond in a.conditions}
    (out / "predictions.json").write_text(json.dumps({"label": "SECOND RUN (extractive inputs)" + (" OFFLINE SMOKE TEST: stub LLM / scripted pipeline, not results" if a.smoke else ""),
                                                      "stamp": stamp, "population": man, "cases": meta, "predictions": preds, "usage": usage}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    if a.smoke:
        (out / "smoke_prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved -> {out / 'predictions.json'}")
    failed = sum(u["counts"]["failed_after_retries"] for u in usage.values())
    return 4 if failed and a.go else 0


if __name__ == "__main__":
    raise SystemExit(main())
