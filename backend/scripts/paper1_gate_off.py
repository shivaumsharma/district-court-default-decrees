"""PREPARED, NOT RUN: re-run the staged pipeline on the dev cases the safety gate ESCALATED, with the gate switched off, as a separate labelled condition.

Question it answers: when the gate abstains, would the pipeline have been right? (the gate's cost in coverage against its benefit). It is NOT part of the
main run and its numbers must never be mixed into the main table: every output is labelled "llm_pipeline_gate_off" and written to its own folder.

  python -m scripts.paper1_gate_off                       dry run (default): the plan and a cost/time estimate, nothing is called
  python -m scripts.paper1_gate_off --go                  run it; refuses unless the main run has finished all its pipeline cases and no run process is alive
  options: --disable pre post   which checkpoints to switch off (default both: pre = criminal-matter / out-of-scope keywords, post = confidence floor,
           fewer than 2 precedents, agent disagreement). Use `--disable post` to keep the criminal and out-of-scope keyword checks on.

How the gate is switched off: this script wraps app.core.safety_gate.check_escalation (the single entry point graph.py calls) inside its own process. Nothing under
backend/app is edited, so the watchdog's code guard for the main run is unaffected. The wrapper still CALLS the real gate and records which conditions would have
fired for each case (pre / post), then returns "no escalation" for the disabled checkpoints. Same retrieval setup as the main run (dev precedents, sibling
exclusions, keyword retrieval forced); dev ids only; cases escalated for a reason that is not the gate (none known) stay escalated and are counted as such.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, ".")
from scripts import paper1_district_dev as dd  # noqa: E402

DATA = dd.DATA
SYSTEM = "llm_pipeline_gate_off"
MAIN_OUT = DATA / "paper1" / "district_dev"
GATE_OUT = DATA / "paper1" / "district_dev_gate_off"


def make_gate_wrapper(original, disable: set[str], record: dict, lock: threading.Lock):
    """Wrap check_escalation. `disable` is a subset of {"pre", "post"}. Every result of the real gate is recorded per case id; a disabled checkpoint returns None."""
    def wrapper(case_input, pipeline_output=None):
        res = original(case_input, pipeline_output)
        stage = "pre" if pipeline_output is None else "post"
        if res is not None:
            cid = getattr(case_input, "case_id", None) or (case_input.get("case_id") if isinstance(case_input, dict) else None)
            with lock:
                record.setdefault(cid, {}).setdefault(stage, []).extend(res.triggered_conditions)
        return None if (res is not None and stage in disable) else res
    return wrapper


def main_run_state(main_out: Path, log: Path) -> dict:
    """Counts from the main run's files: pipeline cases done, escalated ids, population, and whether a run process looks alive."""
    done, esc, ts = 0, [], []
    if (main_out / "checkpoint.jsonl").exists():
        for ln in (main_out / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r["system"] == "llm_pipeline":
                    done += 1
                    ts.append(r.get("t") or 0.0)
                    if (r["pred"] or {}).get("escalated"):
                        esc.append(r["case_id"])
    import re
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    starts = [m.start() for m in re.finditer(r"dev cases in manifest", text)]
    m = re.search(r"run population ([\d,]+)", text[starts[-1]:] if starts else text)
    return {"pipeline_done": done, "escalated_ids": esc, "population": int(m.group(1).replace(",", "")) if m else None, "timestamps": ts}


def estimate(state: dict, ledger_cost: float) -> dict:
    """Cost and time of the rerun from what the main run has shown so far. Cost range: low = spend spread over every pipeline case (escalated ones cost as much as
    answered ones), high = all the spend attributed to answered cases only (escalated ones were cheap because they stopped early), the conservative bound."""
    done, esc = state["pipeline_done"], len(state["escalated_ids"])
    answered = done - esc
    pop = state["population"] or done
    share = esc / done if done else 0.0
    n_esc = esc if done >= pop else round(share * pop)
    ts = sorted(state["timestamps"])
    active = sum(b - a for a, b in zip(ts, ts[1:]) if b - a < 120)          # seconds the run was actually working (gaps of 2 min or more are downtime)
    out = {"escalated_so_far": esc, "pipeline_done": done, "population": pop, "escalation_share": share, "projected_cases": n_esc,
           "projection": "exact" if done >= pop else f"projected from the first {done:,} cases at {100 * share:.1f}% escalated (loose)"}
    if answered > 0 and done > 0 and active > 0:
        out["cost_inr_excl_gst_range"] = [round(n_esc * ledger_cost / done, 0), round(n_esc * ledger_cost / answered, 0)]
        out["hours_range"] = [round(n_esc * active / done / 3600, 1), round(n_esc * active / answered / 3600, 1)]
    return out


def ledger_pipeline_cost(main_out: Path) -> float:
    latest: dict = {}
    p = main_out / "cost_ledger.jsonl"
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if not r.get("one_off") and r["system"] == "llm_pipeline":
                    latest[r["inv"]] = r["cost_inr_excl_gst"] or 0.0
    return sum(latest.values())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(MAIN_OUT))
    ap.add_argument("--log", default=str(DATA.parent.parent / "logs" / "district_dev_run.log"))
    ap.add_argument("--out", default=str(GATE_OUT))
    ap.add_argument("--disable", nargs="+", choices=["pre", "post"], default=["pre", "post"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--go", action="store_true", help="actually run (default is a dry run)")
    ap.add_argument("--limit", type=int, default=None, help="first N escalated cases only (smoke test)")
    a = ap.parse_args()
    state = main_run_state(Path(a.run), Path(a.log))
    est = estimate(state, ledger_pipeline_cost(Path(a.run)))
    label = f"CONDITION {SYSTEM}: pipeline with the safety gate OFF at {'+'.join(a.disable)}, on dev cases the gate escalated in the main run"
    print(label)
    print(json.dumps(est, indent=1))
    if not a.go:
        print("DRY RUN: nothing was called. Re-run with --go after the main run has finished.")
        return 0
    if state["population"] is None or state["pipeline_done"] < state["population"]:
        print(f"Refusing: the main run has not finished its pipeline phase ({state['pipeline_done']:,} of {state['population']}).")
        return 2
    if main_alive_pids():
        print("Refusing: a main-run process is still alive.")
        return 2
    return run(a, state)


def main_alive_pids() -> list[int]:
    from scripts.district_watchdog import find_run_pids

    return find_run_pids()


def run(a, state) -> int:
    from scripts import eval_models

    ids = state["escalated_ids"][: a.limit] if a.limit else state["escalated_ids"]
    manifest, cases_p, cache = DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon"
    sibling_map, err = dd.load_sibling_exclusions(DATA / "sibling_exclusions.json", DATA / "dev_precedents.json", manifest)
    if err:
        print(f"Refusing: {err}")
        return 2
    if dd.dev_precedents_outside_dev(DATA / "dev_precedents.json", manifest):
        print("Refusing: dev precedents sourced outside the dev split")
        return 2
    stamp = eval_models.pin(use_llm=True)
    os.environ.setdefault("DIGINYAYA_APPEARANCE_PATH", str(DATA / "respondent_appearance.json"))
    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_paper1_district_gate_off.db")
    os.environ["DIGINYAYA_EXTRA_PRECEDENTS"] = str((DATA / "dev_precedents.json").resolve())
    os.environ["DIGINYAYA_RETRIEVAL"] = "keyword"
    from app import db, llm, rag
    from app.core import safety_gate
    from scripts.paper1_hc_dev import pipeline_decide

    rag.set_sibling_exclusions(sibling_map)
    db.init_db()
    cases = [c for c in dd.load_dev_district(manifest, cases_p, cache) if c["case_id"] in set(ids)]
    cases, rw = dd.attach_real_winner_complete(cases, a.workers)
    if rw.get("failed"):
        print(f"Refusing: {rw['failed']} winner readings fail at the API")
        return 3
    dd.add_appearance(cases)
    record: dict = {}
    safety_gate.check_escalation = make_gate_wrapper(safety_gate.check_escalation, set(a.disable), record, threading.Lock())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = dd.Checkpoint(out / "checkpoint.jsonl")
    u = dd.run_system(SYSTEM, cases, lambda c: pipeline_decide(c, True, False), ck, a.workers, llm)
    (out / "gate_off_triggers.json").write_text(json.dumps(record), encoding="utf-8")
    preds = [ck.get(SYSTEM, c["case_id"]) or {"failed": True} for c in cases]
    ans = [(p.get("claimant_prevailed_ai"), c["y"]) for p, c in zip(preds, cases) if isinstance(p.get("claimant_prevailed_ai"), bool)]
    zero = {}
    for ln in (Path(a.run) / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(ln) if ln.strip() else None
        if r and r["system"] == "llm_zero_shot_retrieval":
            zero[r["case_id"]] = r["pred"].get("claimant_prevailed_ai")
    zs = [(zero[c["case_id"]], c["y"]) for c in cases if isinstance(zero.get(c["case_id"]), bool)]
    summary = {"condition": SYSTEM, "gate_disabled_at": a.disable, "stamp": stamp, "cases": len(cases), "answered": len(ans),
               "accuracy_on_answered": sum(p == y for p, y in ans) / len(ans) if ans else None, "claimant_base_rate": sum(c["y"] for c in cases) / len(cases) if cases else None,
               "zero_shot_accuracy_same_cases": sum(p == y for p, y in zs) / len(zs) if zs else None, "zero_shot_n": len(zs), "usage": u,
               "conditions_that_would_have_fired": {k: sum(1 for v in record.values() if k in v) for k in ("pre", "post")},
               "label": "SEPARATE CONDITION: never mix with the main table; the cases were selected BECAUSE the gate escalated them"}
    (out / "gate_off_results.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))
    return 0 if u["counts"]["failed_after_retries"] == 0 else 4


if __name__ == "__main__":
    raise SystemExit(main())
