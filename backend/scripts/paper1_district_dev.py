"""Paper-1 run on the district-court DEV split (run this on the machine that holds the corpus; it cannot run without it).

What it runs, on the dev ids of the frozen manifest (data_cache/heldout_manifest_all.json, scripts/freeze_district_all.py) and never on a test id:
  llm_pipeline             : the full staged pipeline with the LLM engine (`judge_real_outcomes.run_and_capture(live_llm=True)`), every dev case.
  llm_zero_shot_retrieval  : one LLM call per case with retrieved precedents, every dev case.
  (optional baselines, no LLM: always_claimant, stratified_random, ending_aware_rule, tfidf_lr; and --systems rule_engine for the scripted engine.)
"Pipeline on contested" is the contested subset of the one all-dev pipeline run (a case's prediction does not depend on the other cases), so it is analysed from the same predictions
with `paper1_analyze --subset contested`; running it twice would only repeat the same calls and pay for them again.

Population: every dev case with a determinable real winner, always. The old "judged" set (cases that have a row in the v1 verdict file) is the rule-based engine's NON-escalated cases (about
65%), a selection effect; it is NOT a separate run. Each case is annotated `v1_judged` (True/False, or None when the verdict file is absent) and the restriction is applied at analysis time:
`paper1_analyze --subset judged` (and `--subset contested`, or both).
Real winner: label/disposal field, else the ending tag where it fixes the winner (ex parte decreed, decreed, dismissed), else the cached LLM reading (`judge_real_outcomes.real_winner`).
Counts per source are printed and saved. `undetermined` cases are excluded and counted.
Abstentions (escalation, LLM failure) are stored as such; paper1_analyze counts them wrong over ALL cases and reports coverage.
Cost: tokens per phase come from the LLM client; rupees use eval_models.PRICE_INR_PER_M (sarvam-105b: Rs 15 / 1M input, Rs 60 / 1M output, excl. GST), logged per phase and in total.
Resumable: every finished (system, case) is appended to <out>/checkpoint.jsonl; rerunning continues. A failed or breaker-blocked call is NEVER saved as finished
(it goes to <out>/failures.jsonl for audit): it is retried in rounds, then on every rerun. The run ends with succeeded / failed after retries / escalated per system,
and exits 4 if anything still fails. It refuses to start when winner readings fail at the API (that would silently shrink the population). Refuses to start unless the git tag `district-split-v1` exists (the freeze), or
--allow-untagged is given (for a smoke test with --limit only).

  git tag district-split-v1                      # after freeze_district_all and committing docs/paper/district_split_freeze.json
  SARVAM_API_KEY=... python -m scripts.paper1_district_dev --out data_cache/paper1/district_dev
  python -m scripts.paper1_analyze --run data_cache/paper1/district_dev --reference llm_pipeline --subset contested --report ../docs/paper/results/district_dev_contested.md
  python -m scripts.paper1_analyze --run data_cache/paper1/district_dev --reference llm_pipeline --subset judged --report ../docs/paper/results/district_dev_v1judged.md   # v1-comparable view
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, ".")
from scripts import eval_models  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data_cache"
FREEZE_TAG = "district-split-v1"
LLM_SYSTEMS = ["llm_pipeline", "llm_zero_shot_retrieval"]
BASELINES = ["always_claimant", "stratified_random", "ending_aware_rule", "tfidf_lr"]


def freeze_tag_exists(tag: str = FREEZE_TAG) -> bool:
    try:
        return tag in subprocess.run(["git", "tag", "--list", tag], capture_output=True, text=True, check=True).stdout.split()
    except Exception:
        return False


def dev_precedents_outside_dev(precedents_path: Path, manifest_path: Path) -> list[str]:
    """source_case_ids of dev precedents that are NOT dev ids of the frozen manifest (empty = safe). Guards against a stale or wrongly built file."""
    dev = set(json.loads(manifest_path.read_text(encoding="utf-8"))["dev_ids"])
    return [str(p.get("source_case_id")) for p in json.loads(precedents_path.read_text(encoding="utf-8")) if p.get("source_case_id") not in dev]


def load_sibling_exclusions(path: Path, precedents_path: Path, manifest_path: Path) -> tuple[dict, str]:
    """(case_id -> [source_case_id], "") or ({}, reason it cannot be used). It must have been built against THIS dev-precedent file and name only dev ids."""
    import hashlib

    if not path.exists():
        return {}, (f"{path} not found. Build it: python -m scripts.sibling_exclusions  (a dev case must not be shown a near-copy of itself)")
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("dev_precedents_sha256") != hashlib.sha256(precedents_path.read_bytes()).hexdigest():
        return {}, f"{path} was built against a different dev-precedent file; rebuild it (python -m scripts.sibling_exclusions)"
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    dev, test = set(man["dev_ids"]), set(man["test_ids"])
    ex = d.get("exclusions") or {}
    named = set(ex) | {s for v in ex.values() for s in v}
    if named & test or not named <= dev:
        return {}, f"{path} names ids that are not in the frozen dev split"
    return ex, ""


def load_dev_district(manifest_path: Path, cases_path: Path, cache_dir: Path) -> list[dict]:
    """Dev cases only, tagged, in a fixed order. Raises if a test id is present in the result."""
    from scripts.freeze_district_all import state_of
    from scripts.tag_disposal import tag_cases

    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    dev, test = set(man["dev_ids"]), set(man["test_ids"])
    cases = [c for c in json.loads(cases_path.read_text(encoding="utf-8")) if c.get("case_id") in dev]
    tagged, _ = tag_cases(cases, cache_dir)
    if any(c["case_id"] in test for c in tagged):
        raise RuntimeError("a test-split case entered the dev set")
    for c in tagged:
        c["state"] = state_of(c)
    tagged.sort(key=lambda c: c["case_id"])
    return tagged


def attach_real_winner(cases: list[dict], workers: int = 3) -> tuple[list[dict], dict]:
    """Add `y` and `y_source`; drop undetermined. Returns (kept cases, counts by source incl. excluded)."""
    from scripts import judge_real_outcomes as j

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        rw = list(pool.map(j.real_winner, cases))
    kept, counts = [], {}
    for c, r in zip(cases, rw):
        counts[r["source"]] = counts.get(r["source"], 0) + 1
        if isinstance(r["value"], bool):
            c["y"], c["y_source"] = r["value"], r["source"]
            kept.append(c)
        else:
            counts["excluded_undetermined"] = counts.get("excluded_undetermined", 0) + 1
    return kept, counts


def add_appearance(cases: list[dict]) -> None:
    from scripts.run_real_judgment_eval import _respondent_appeared

    for c in cases:
        c["respondent_appeared"] = _respondent_appeared(c)


def is_failure(pred) -> bool:
    """A prediction that is NOT a real answer: no result, an explicit failure, or the pipeline's 'LLM never became available' marker.
    An escalation ({"escalated": True}) is a legitimate abstention, not a failure."""
    return not isinstance(pred, dict) or not pred or bool(pred.get("failed")) or bool(pred.get("llm_fallback_unresolved"))


class Checkpoint:
    """Append-only record of FINISHED (system, case) predictions. A failed or breaker-blocked call is never 'done': it goes to
    failures.jsonl (audit trail only) and is retried, in this run and on every resume. Failure rows found in an older checkpoint are ignored on load."""

    def __init__(self, path: Path):
        self.path, self.lock, self.done = path, threading.Lock(), {}
        self.failures_path = path.with_name("failures.jsonl")
        self.ledger_path = path.with_name("cost_ledger.jsonl")
        self.invocation = f"{time.time_ns()}-{os.getpid()}"        # one id per launch; the ledger sums spend across launches
        self.ignored_legacy_failures = 0
        if path.exists():
            for ln in path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if is_failure(r["pred"]):
                        self.ignored_legacy_failures += 1
                        continue
                    self.done[(r["system"], r["case_id"])] = r["pred"]

    def get(self, system: str, cid: str):
        return self.done.get((system, cid))

    def put(self, system: str, cid: str, pred) -> bool:
        """Saves a real prediction (True). A failure is logged for audit and NOT saved as done (False)."""
        with self.lock:
            if is_failure(pred):
                with self.failures_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"system": system, "case_id": cid, "pred": pred, "t": time.time()}, ensure_ascii=False) + "\n")
                return False
            self.done[(system, cid)] = pred
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"system": system, "case_id": cid, "pred": pred, "t": time.time()}, ensure_ascii=False) + "\n")
            return True


    def ledger(self, system: str, usage: dict, cost) -> None:
        """Cumulative usage of THIS launch for one system (llm usage totals reset at the start of each system). Survives a kill: written at every
        progress step, so district_status can sum spend across restarts (per launch and system take the latest row, then add)."""
        with self.lock:
            with self.ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"inv": self.invocation, "system": system, "prompt_tokens": usage.get("prompt_tokens", 0),
                                    "completion_tokens": usage.get("completion_tokens", 0), "cost_inr_excl_gst": cost, "t": time.time()}) + "\n")


def count_outcomes(name: str, cases: list[dict], ck: Checkpoint) -> dict:
    """succeeded = real prediction; escalated = the pipeline's own abstention; failed = nothing saved (still to retry)."""
    got = [ck.get(name, c["case_id"]) for c in cases]
    escalated = sum(1 for p in got if p is not None and p.get("escalated"))
    failed = sum(1 for p in got if p is None)
    return {"succeeded": len(got) - failed - escalated, "failed_after_retries": failed, "escalated": escalated, "total": len(got)}


def run_system(name: str, cases: list[dict], fn, ck: Checkpoint, workers: int, llm, log_every: int = 200,
               retry_rounds: int = 3, retry_wait: float = 60.0, pause_after: int = 20, pause_seconds: float = 300.0) -> dict:
    """Runs fn over the cases not yet in the checkpoint; returns usage and cost for THIS invocation (a resumed run reports only what it newly spent).

    Failures (no result, exception, LLM unavailable) are never checkpointed as done. After the first pass the failed cases are retried up to
    `retry_rounds` times, waiting `retry_wait` s between rounds; `pause_after` consecutive failures pause every worker for `pause_seconds`
    (an outage should not burn through thousands of cases). Whatever is still failing stays out of the checkpoint, so the next run retries it."""
    todo = [c for c in cases if ck.get(name, c["case_id"]) is None]
    llm.reset_usage_totals()
    t, n_done, n_fail, consecutive = time.time(), 0, 0, 0
    lock = threading.Lock()

    def one(c: dict) -> None:
        nonlocal n_done, n_fail, consecutive
        try:
            pred = fn(c)
        except Exception as e:  # noqa: BLE001 - one bad case must not end a 20-hour run
            print(f"  {name}: {c['case_id']} raised {type(e).__name__}: {str(e)[:160]}", flush=True)
            pred = None
        ok = ck.put(name, c["case_id"], pred)
        with lock:
            n_done += 1
            if ok:
                consecutive = 0
            else:
                n_fail += 1
                consecutive += 1
                if consecutive >= pause_after:
                    print(f"  {name}: {consecutive} failures in a row; pausing all workers {pause_seconds:.0f}s", flush=True)
                    time.sleep(pause_seconds)
                    consecutive = 0
            if n_done % log_every == 0:
                u = llm.get_usage_totals()
                cost = eval_models.cost_inr(u["prompt_tokens"], u["completion_tokens"])
                tail = f", {u['total_tokens']:,} tokens, Rs {cost:.2f} so far" if cost is not None else ""
                ck.ledger(name, u, cost)
                print(f"  {name}: {n_done}/{len(todo)} new cases, {n_fail} failed this pass{tail}", flush=True)

    pending = todo
    for rnd in range(retry_rounds + 1):
        if not pending:
            break
        if rnd:
            print(f"  {name}: retry round {rnd}/{retry_rounds}: {len(pending)} failed cases, waiting {retry_wait:.0f}s first", flush=True)
            time.sleep(retry_wait)
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, pending))
        pending = [c for c in cases if ck.get(name, c["case_id"]) is None]
    u = llm.get_usage_totals()
    cost = eval_models.cost_inr(u["prompt_tokens"], u["completion_tokens"])
    counts = count_outcomes(name, cases, ck)
    ck.ledger(name, u, cost)
    print(f"  {name}: succeeded {counts['succeeded']:,}, failed after retries {counts['failed_after_retries']:,}, escalated {counts['escalated']:,} (of {counts['total']:,})", flush=True)
    return {**u, "seconds": round(time.time() - t, 1), "new_cases": len(todo), "cases": len(cases), "cost_inr_excl_gst": cost, "counts": counts,
            "price_per_m_inr": eval_models.PRICE_INR_PER_M.get(eval_models.pipeline_model()), "live_llm": True}


def attach_real_winner_complete(cases: list[dict], workers: int = 3, rounds: int = 4, wait: float = 60.0) -> tuple[list[dict], dict]:
    """attach_real_winner, but a winner reading that FAILED (API error, not 'undetermined') is retried, because dropping it would silently shrink and
    bias the population. Failed readings are not cached, so each round only re-asks the ones that failed. May still return counts['failed'] > 0."""
    kept, counts = attach_real_winner(cases, workers)
    for rnd in range(1, rounds + 1):
        if not counts.get("failed"):
            break
        print(f"  winner reading: {counts['failed']} readings failed (API); retry {rnd}/{rounds} after {wait:.0f}s", flush=True)
        time.sleep(wait)
        kept, counts = attach_real_winner(cases, workers)
    return kept, counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(DATA / "heldout_manifest_all.json"))
    ap.add_argument("--cases", default=str(DATA / "eval_judgments_with_signals.json"))
    ap.add_argument("--cache-dir", default=str(DATA / "indiankanoon"))
    ap.add_argument("--verdicts", default=str(DATA / "real_judgment_verdict_comparison_v2.json"))
    ap.add_argument("--systems", nargs="+", default=LLM_SYSTEMS + BASELINES)
    ap.add_argument("--limit", type=int, default=None, help="smoke test on the first N dev cases")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="data_cache/paper1/district_dev")
    ap.add_argument("--allow-untagged", action="store_true", help="skip the freeze-tag check (smoke tests with --limit only)")
    ap.add_argument("--dev-precedents", default=str(DATA / "dev_precedents.json"),
                    help="precedents built from the DEV split (scripts/build_dev_precedents.py); loaded on top of the 217 bundled ones, as the prereg registers")
    ap.add_argument("--no-dev-precedents", action="store_true", help="retrieve from the 217 bundled precedents only (a deviation from the prereg; say so in the report)")
    ap.add_argument("--sibling-exclusions", default=str(DATA / "sibling_exclusions.json"),
                    help="scripts/sibling_exclusions.py output: per dev case, dev precedents that are near-copies of it (same facts or rare names) and are never shown for it")
    ap.add_argument("--no-sibling-exclusions", action="store_true", help="only block a case's own precedent (a deviation from the prereg; say so in the report)")
    a = ap.parse_args()
    if not freeze_tag_exists() and not (a.allow_untagged and a.limit):
        print(f"Refusing to run: the git tag {FREEZE_TAG} does not exist. Freeze the split first (python -m scripts.freeze_district_all, commit docs/paper/district_split_freeze.json, git tag {FREEZE_TAG}).")
        return 2
    if a.no_dev_precedents:
        os.environ.pop("DIGINYAYA_EXTRA_PRECEDENTS", None)
        print("retrieval: 217 bundled precedents only (--no-dev-precedents)")
    else:
        if not Path(a.dev_precedents).exists():
            print(f"Refusing to run: {a.dev_precedents} not found. Build it from the district dev split first:\n"
                  "  python -m scripts.build_dev_precedents --verdicts data_cache/real_judgment_verdict_comparison_v2.json --manifest data_cache/heldout_manifest_all.json --out data_cache/dev_precedents.json")
            return 2
        os.environ["DIGINYAYA_EXTRA_PRECEDENTS"] = str(Path(a.dev_precedents).resolve())      # read by app.data.loader.load_precedents at first use
        import hashlib
        print(f"retrieval: 217 bundled + dev-derived precedents from {a.dev_precedents} (sha256 {hashlib.sha256(Path(a.dev_precedents).read_bytes()).hexdigest()})")
    for p in (a.manifest, a.cases):
        if not Path(p).exists():
            print(f"Not found: {p}. This run needs the district corpus on this machine.")
            return 2
    sibling_map: dict = {}
    if not a.no_dev_precedents and not a.no_sibling_exclusions:
        sibling_map, err = load_sibling_exclusions(Path(a.sibling_exclusions), Path(a.dev_precedents), Path(a.manifest))
        if err:
            print(f"Refusing to run: {err}")
            return 2
    if not a.no_dev_precedents:
        bad = dev_precedents_outside_dev(Path(a.dev_precedents), Path(a.manifest))
        if bad:
            print(f"Refusing to run: {len(bad)} dev precedents are sourced from cases that are not in the frozen dev split (e.g. {bad[:3]}). The test split must never feed retrieval.")
            return 2
    stamp = eval_models.pin(use_llm=True)
    os.environ.setdefault("DIGINYAYA_APPEARANCE_PATH", str(DATA / "respondent_appearance.json"))
    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_paper1_district.db")
    from app import db, llm, rag
    from scripts.paper1_hc_dev import baseline_predictions, llm_decide, pipeline_decide

    os.environ["DIGINYAYA_RETRIEVAL"] = "keyword"       # same method as the High Court pilot (no embedding service there); recorded per retrieval and checked at the end
    rag.set_sibling_exclusions(sibling_map)
    print(f"retrieval method: keyword (forced); sibling exclusions: {sum(len(v) for v in sibling_map.values()):,} case-precedent pairs over {len(sibling_map):,} dev cases"
          if sibling_map else "retrieval method: keyword (forced); sibling exclusions: none loaded")
    db.init_db()
    cases = load_dev_district(Path(a.manifest), Path(a.cases), Path(a.cache_dir))
    n_dev = len(cases)
    judged = {v["case_id"] for v in json.loads(Path(a.verdicts).read_text(encoding="utf-8"))} if Path(a.verdicts).exists() else None
    for c in cases:
        c["v1_judged"] = None if judged is None else c["case_id"] in judged
    if a.limit:
        cases = cases[: a.limit]
    cases, rw_counts = attach_real_winner_complete(cases, a.workers)
    if rw_counts.get("failed"):
        print(f"Refusing to run: {rw_counts['failed']} winner readings still fail at the API, which would silently drop those cases from the population. "
              f"Re-run when the API is healthy (failed readings are not cached, so only those are re-asked). winner sources {rw_counts}")
        return 3
    add_appearance(cases)
    contested = sum(1 for c in cases if (c.get("source") or {}).get("disposal") in ("decreed", "dismissed"))
    print(f"dev cases in manifest {n_dev:,}; run population {len(cases):,} with a determinable winner; contested {contested:,}; v1-judged {sum(1 for c in cases if c.get('v1_judged')):,}; winner sources {rw_counts}")
    print(f"models: pipeline={stamp['pipeline_model']} judge={stamp['judge_model']}; rule: no answer counts as wrong in the analysis, coverage reported", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = Checkpoint(out / "checkpoint.jsonl")
    usage: dict[str, dict] = {}
    fns = {"llm_pipeline": lambda c: pipeline_decide(c, True, False), "llm_zero_shot_retrieval": lambda c: llm_decide(c, True),
           "rule_engine": lambda c: pipeline_decide(c, False, False)}
    for name in a.systems:
        if name in fns:
            os.environ["DIGINYAYA_USE_LLM"] = "0" if name == "rule_engine" else "1"
            usage[name] = run_system(name, cases, fns[name], ck, a.workers, llm)
            print(f"{name}: {usage[name]}", flush=True)
    # baselines need labels on the dev cases; tfidf is out-of-fold within this population
    for c in cases:
        c["claimant_prevailed_real_label"] = c["y"]
    try:
        base = baseline_predictions(cases)
    except ValueError as e:        # a --limit smoke test whose cases all share one outcome cannot fit the tfidf baseline
        print(f"baselines skipped: {e}")
        base = {}
    preds = {k: [{"claimant_prevailed_ai": v} for v in vs] for k, vs in base.items() if k in a.systems}
    for name in a.systems:
        if name in fns:
            preds[name] = [ck.get(name, c["case_id"]) or {"failed": True} for c in cases]
    total_cost = sum(u["cost_inr_excl_gst"] or 0 for u in usage.values())
    (out / "predictions.json").write_text(json.dumps({
        "stamp": stamp, "split": "district_dev", "n": len(cases), "population": "all dev cases with a determinable winner",
        "label": "winner: disposal field / ending tag where unambiguous / cached LLM reading; ending tag and LLM reading unvalidated, pending validation",
        "real_winner_sources": rw_counts,
        "cases": [{"case_id": c["case_id"], "y": c["y"], "y_source": c["y_source"], "category": c["category"], "year": (c.get("source") or {}).get("year"),
                   "state": c["state"], "court": (c.get("source") or {}).get("court"), "ending": (c.get("source") or {}).get("disposal"),
                   "respondent_appeared": c.get("respondent_appeared"), "v1_judged": c.get("v1_judged")} for c in cases],
        "retrieval": {"method_counts_this_invocation": rag.method_counts(), "dev_precedents": None if a.no_dev_precedents else a.dev_precedents,
                      "sibling_exclusion_pairs": sum(len(v) for v in sibling_map.values())},
        "predictions": preds, "usage": usage, "total_cost_inr_excl_gst": total_cost}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"retrieval methods used this invocation: {rag.method_counts()}")
    print(f"saved -> {out / 'predictions.json'}; total cost this invocation Rs {total_cost:.2f} excl. GST")
    print("RUN SUMMARY (per LLM system: succeeded / failed after retries / escalated)")
    n_failed = 0
    for name, u in usage.items():
        c = u["counts"]
        n_failed += c["failed_after_retries"]
        print(f"  {name}: {c['succeeded']:,} / {c['failed_after_retries']:,} / {c['escalated']:,}  of {c['total']:,}")
    if n_failed:
        print(f"{n_failed:,} cases are still failing and are NOT in the checkpoint; run the same command again to retry only those.")
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
