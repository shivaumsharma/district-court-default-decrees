"""Watchdog for the district dev run. Run it every 2 hours (read-only unless the run died):

  python -m scripts.district_watchdog                 (from backend/; prints one JSON object)

Checks: (1) is the run process alive; (2) failures above 1% of attempted cases; (3) progress stalled (no result saved for 30 min while alive);
(4) did it finish. If the run DIED it is resumed (same command, from the checkpoint) provided the run code still matches the commit it was
launched from and fewer than 3 resumes happened in 24 h; the process is started through WMI so it is not a child of the Claude app (an app
restart killed the first process on 2026-11-11 at 15:52). The JSON has "notify": a short message when the user should hear about something
(died, failures, stalled, finished, resume blocked), else null: the caller notifies only when it is not null.
State (resume times) lives in <out>/watchdog_state.json."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # backend/
REPO = ROOT.parent
RUN_COMMIT = "cfae929bd004c9825ec045bf3ff940d2ca101ea8"
RUN_FILES = ["backend/app", "backend/scripts/paper1_district_dev.py", "backend/scripts/paper1_hc_dev.py", "backend/scripts/sibling_exclusions.py",
             "backend/scripts/judge_real_outcomes.py", "backend/scripts/eval_models.py"]
SYSTEMS = ["llm_pipeline", "llm_zero_shot_retrieval"]
FAIL_SHARE, MIN_ATTEMPTED, STALL_MIN, MAX_RESUMES_24H = 0.01, 200, 30.0, 3
WORKERS = 5          # worker threads of the main run; raised from 3 on 2026-11-11 22:2x (the API sustained ~100 calls/min in the pre-warm; the run used ~44/min)


def _rows(path: Path):
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                yield json.loads(ln)


def snapshot(out: Path, log: Path) -> dict:
    """Everything the decision needs, from the files the run writes."""
    done = {s: 0 for s in SYSTEMS}
    last_t = 0.0
    ok = set()
    for r in _rows(out / "checkpoint.jsonl"):
        if r["system"] in done:
            done[r["system"]] += 1
            ok.add((r["system"], r["case_id"]))
            last_t = max(last_t, r.get("t") or 0.0)
    failed_ever = {(r["system"], r["case_id"]) for r in _rows(out / "failures.jsonl")}
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    starts = [m.start() for m in re.finditer(r"dev cases in manifest", text)]
    seg = text[starts[-1]:] if starts else text
    pop = re.search(r"run population ([\d,]+)", seg)
    finished, still_failing = False, 0
    if "RUN SUMMARY" in seg:
        lines = seg[seg.index("RUN SUMMARY"):].splitlines()[1:3]
        still_failing = sum(int(m.group(1).replace(",", "")) for ln in lines for m in [re.search(r": [\d,]+ / ([\d,]+) /", ln)] if m)
        finished = still_failing == 0
    return {"done": done, "done_total": sum(done.values()), "last_result_t": last_t, "failed_ever": len(failed_ever), "open_failed": len(failed_ever - ok),
            "population": int(pop.group(1).replace(",", "")) if pop else None, "finished": finished, "ended_with_failures": still_failing}


def decide(snap: dict, alive: bool, now: float, resumes_24h: int, guard_ok: bool) -> dict:
    """Pure decision: which issues exist, whether to resume, what to tell the user (None = stay quiet)."""
    issues: list[str] = []
    resume = False
    if snap["finished"] and not alive:
        return {"status": "finished", "issues": [], "resume": False, "notify": f"District run FINISHED: {snap['done_total']:,} predictions saved, 0 failing."}
    if not alive:
        why = f"ended with {snap['ended_with_failures']} failing cases" if snap["ended_with_failures"] else "process is not running"
        if not guard_ok:
            issues.append(f"died ({why}); NOT resumed: run code differs from the launch commit")
        elif resumes_24h >= MAX_RESUMES_24H:
            issues.append(f"died ({why}); NOT resumed: already resumed {resumes_24h}x in 24h")
        else:
            resume = True
            issues.append(f"died ({why}); resumed automatically")
    else:
        age = (now - snap["last_result_t"]) / 60 if snap["last_result_t"] else None
        if age is not None and age > STALL_MIN:
            issues.append(f"stalled: no result saved for {age:.0f} min")
    attempted = snap["done_total"] + snap["open_failed"]
    if attempted >= MIN_ATTEMPTED and snap["failed_ever"] / attempted > FAIL_SHARE:
        issues.append(f"failures {snap['failed_ever']:,} of {attempted:,} cases ({100 * snap['failed_ever'] / attempted:.1f}% > 1%)")
    done = f"{snap['done_total']:,} saved" + (f" of {2 * snap['population']:,}" if snap["population"] else "")
    msg = ("District run: " + "; ".join(issues) + f" [{done}]")[:195] if issues else None
    return {"status": "problem" if issues else "ok", "issues": issues, "resume": resume, "notify": msg}


def find_run_pids() -> list[int]:
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'scripts.paper1_district_dev' } "
          "| ForEach-Object { $_.ProcessId }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60)
    return [int(x) for x in r.stdout.split() if x.strip().isdigit()]


def code_matches_launch_commit() -> bool:
    return subprocess.run(["git", "diff", "--quiet", RUN_COMMIT, "--", *RUN_FILES], cwd=REPO).returncode == 0


def launch_via_wmi(log: Path, out_rel: str = "data_cache/paper1/district_dev", workers: int = WORKERS) -> int:
    """Start the run through WMI so it is not in the caller's process tree (survives an app restart). Appends to the log; returns the launcher PID."""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    cmd = (f'cmd.exe /c "set PYTHONUTF8=1& set APPDATA={os.environ.get("APPDATA", "")}& echo ===== RESUME {stamp} by district_watchdog, run code commit {RUN_COMMIT} ===== >> "{log}" '
           f'& "{sys.executable}" -u -m scripts.paper1_district_dev --workers {workers} --out {out_rel} >> "{log}" 2>&1"')
    ps = (f"$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = '{cmd.replace(chr(39), chr(39) * 2)}'; CurrentDirectory = '{ROOT}' }}; "
          "if ($r.ReturnValue -ne 0) { exit 1 } else { $r.ProcessId }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"WMI launch failed: {r.stdout} {r.stderr}")
    return int(r.stdout.split()[-1])


def main(argv: list[str] | None = None, *, alive_fn=find_run_pids, guard_fn=code_matches_launch_commit, launch_fn=launch_via_wmi, now: float | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data_cache" / "paper1" / "district_dev"))
    ap.add_argument("--log", default=str(REPO / "logs" / "district_dev_run.log"))
    a = ap.parse_args(argv)
    out, log, now = Path(a.out), Path(a.log), now if now is not None else time.time()
    state_p = out / "watchdog_state.json"
    state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.exists() else {"resumes": []}
    state["resumes"] = [t for t in state["resumes"] if now - t < 86400]
    snap = snapshot(out, log)
    alive = bool(alive_fn())
    d = decide(snap, alive, now, len(state["resumes"]), guard_fn() if not alive else True)
    if d["resume"]:
        try:
            d["launcher_pid"] = launch_fn(log)
            state["resumes"].append(now)
        except Exception as e:  # noqa: BLE001
            d["issues"].append(f"resume FAILED: {str(e)[:80]}")
            d["notify"] = ("District run died and the automatic resume FAILED: " + str(e)[:120])[:195]
            d["resume"] = False
    state["last_check"] = now
    state["last_done_total"] = snap["done_total"]
    out.mkdir(parents=True, exist_ok=True)
    state_p.write_text(json.dumps(state), encoding="utf-8")
    print(json.dumps({**d, "alive": alive, "done_total": snap["done_total"], "done": snap["done"], "failed_ever": snap["failed_ever"], "open_failed": snap["open_failed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
