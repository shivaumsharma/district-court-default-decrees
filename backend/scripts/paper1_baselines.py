"""New non-LLM baselines for Paper 1 (offline, no API). Each writes predictions for one named system, aligned to the cases of a predictions.json, to be merged into a COPY of it.

  procedure_only    MAIN baseline. Logistic regression on the pre-decision procedural cues of `procedural_cue_probe` (ex parte wording, absence, written statement, adjournments, representation, appearance
                    extractor), 5-fold out-of-fold on dev. It shows how far procedure alone goes.
  metadata_length   logistic regression on case metadata only: court, case type (category), year and input length (characters of the case description), 5-fold out-of-fold. No text content.
  (the claimed-amount RELIEF baseline is in scripts/paper1_relief.py)

Out-of-fold means every dev case is predicted by a model that never saw it. On the TEST split these baselines are trained on all dev cases and applied once (`--fit-dev dev.json --apply test.json` is the
laptop path; the cloud tests use dev only).
  python -m scripts.paper1_baselines procedure_only --predictions P --cases C --out B.json
  python -m scripts.paper1_baselines metadata_length --predictions P --cases C --out B.json
  python -m scripts.paper1_baselines merge --predictions P --baseline B.json [--baseline B2.json ...] --out P_new.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, ".")

SEED = 11


def _load_raw_cases(path: str | None) -> dict:
    if not path:
        return {}
    recs = json.loads(Path(path).read_text(encoding="utf-8"))
    return {r["case_id"]: r for r in (recs.values() if isinstance(recs, dict) else recs) if isinstance(r, dict) and r.get("case_id")}


def procedure_only_predictions(pred_doc: dict, raw_cases: dict, seed: int = SEED) -> list[dict]:
    from scripts import procedural_cue_probe as pc

    rows = pc.build_table(pred_doc, raw_cases, "ending", "just_before_judgment")
    usable = [i for i, r in enumerate(rows) if r["features"]["usable"]]
    out: list[dict] = [{"claimant_prevailed_ai": None, "abstained": True, "reason": "no usable pre-decision text"} for _ in rows]
    if len(usable) >= 20 and len({rows[i]["y"] for i in usable}) == 2:
        oof = pc.oof_predictions([rows[i] for i in usable], seed)["logistic"]
        for i, p in zip(usable, oof):
            out[i] = {"claimant_prevailed_ai": bool(p), "abstained": False}
    return out


def metadata_length_predictions(pred_doc: dict, raw_cases: dict, seed: int = SEED, folds: int = 5) -> list[dict]:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cases = pred_doc["cases"]
    y = np.array([bool(c["y"]) for c in cases], dtype=int)
    cat = np.array([[str(c.get("court")), str(c.get("category")), str(c.get("state"))] for c in cases], dtype=object)
    num = np.array([[float(c.get("year") or 0), math.log1p(len((raw_cases.get(c["case_id"]) or {}).get("case_description") or ""))] for c in cases])
    k = max(2, min(folds, int(y.sum()), int(len(y) - y.sum())))
    out = np.zeros(len(y), dtype=int)
    for tr, te in StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(num, y):
        enc = OneHotEncoder(handle_unknown="ignore").fit(cat[tr])
        sc = StandardScaler().fit(num[tr])
        from scipy.sparse import hstack, csr_matrix
        X = lambda idx: hstack([enc.transform(cat[idx]), csr_matrix(sc.transform(num[idx]))]).tocsr()  # noqa: E731
        out[te] = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(X(tr), y[tr]).predict(X(te))
    return [{"claimant_prevailed_ai": bool(p), "abstained": False} for p in out]


def parse_decision(text) -> dict | None:
    """The zero-shot prompt's reply (scripts/paper1_hc_dev.decision_prompt): JSON with a boolean claimant_prevails. Anything else is not an answer."""
    import re

    if not isinstance(text, str):
        return None
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    obj = None
    braces = re.search(r"\{.*\}", t, flags=re.S)
    for cand in [t] + ([braces.group(0)] if braces else []):
        try:
            obj = json.loads(cand)
            break
        except ValueError:
            continue
    if not isinstance(obj, dict) or not isinstance(obj.get("claimant_prevails"), bool):
        return None
    amt = obj.get("relief_amount")
    return {"claimant_prevailed_ai": obj["claimant_prevails"], "relief_amount": amt if isinstance(amt, (int, float)) and not isinstance(amt, bool) else None,
            "reason": str(obj.get("reason", ""))[:200]}


def parse_decision_lenient(text) -> dict | None:
    """Registered 13 Nov 2026 (prereg changelog) for open-model replies only: the strict parse first; else the winner from `"claimant_prevails": true|false`
    in the raw text, only when every occurrence agrees, and the relief amount from `"relief_amount": <number>` with thousands separators removed (else null).
    Nothing else is inferred. Returns the strict result with parse="strict", the fallback with parse="lenient", or None."""
    import re

    got = parse_decision(text)
    if got:
        return {**got, "parse": "strict"}
    if not isinstance(text, str):
        return None
    vals = re.findall(r'"claimant_prevails"\s*:\s*(true|false)\b', text)
    if not vals or len(set(vals)) != 1:
        return None
    m = re.search(r'"relief_amount"\s*:\s*(\d[\d,]*(?:\.\d+)?)', text)
    amt = float(m.group(1).replace(",", "")) if m else None
    r = re.search(r'"reason"\s*:\s*"([^"]*)', text)
    return {"claimant_prevailed_ai": vals[0] == "true", "relief_amount": amt, "reason": (r.group(1) if r else "")[:200], "parse": "lenient"}


def open_model_predictions(pred_doc: dict, results: dict[str, str], lenient: bool = True) -> list[dict]:
    """One prediction per case of `pred_doc`, from runner replies keyed by case id. No usable reply = an abstention (counted wrong by the analysis, shown in coverage).
    lenient=True applies the registered fallback (parse_decision_lenient); lenient=False is the sensitivity row (strict parse only)."""
    out = []
    for c in pred_doc["cases"]:
        txt = results.get(c["case_id"])
        got = parse_decision_lenient(txt) if lenient else (dict(parse_decision(txt), parse="strict") if parse_decision(txt) else None)
        out.append(got if got else {"claimant_prevailed_ai": None, "abstained": True, "reason": "no usable answer from the open model"})
    return out


def read_runner_failures(path: str, task: str | None = None) -> dict[str, str]:
    """case_id -> the LAST raw reply logged in the runner's <out>.failures.jsonl (for cases the runner left unfinished)."""
    res: dict[str, str] = {}
    p = Path(str(path) + ".failures.jsonl")
    if not p.exists():
        return res
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r.get("raw") and (task is None or r.get("task") == task):
                res[r["case_id"]] = r["raw"]
    return res


def read_runner_results(path: str, task: str | None = None) -> dict[str, str]:
    """case_id -> reply text from an open_model_runner.py output file (the last usable line wins when a case appears twice)."""
    res: dict[str, str] = {}
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r.get("text") and (task is None or r.get("task") == task):
                res[r["case_id"]] = r["text"]
    return res


def merge(pred_doc: dict, bases: list[dict]) -> dict:
    out = json.loads(json.dumps(pred_doc))
    for b in bases:
        for system, preds in b["predictions"].items():
            by_id = dict(zip(b["case_ids"], preds))
            miss = [c["case_id"] for c in pred_doc["cases"] if c["case_id"] not in by_id]
            if miss:
                raise ValueError(f"{system}: {len(miss)} cases missing from the baseline file (e.g. {miss[:3]})")
            out["predictions"][system] = [by_id[c["case_id"]] for c in pred_doc["cases"]]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("procedure_only", "metadata_length"):
        p = sub.add_parser(name)
        p.add_argument("--predictions", required=True)
        p.add_argument("--cases", required=True)
        p.add_argument("--out", required=True)
    o = sub.add_parser("import_open", help="import an open-weights model's zero-shot answers (open_model_runner.py output, from local Ollama or Kaggle/Colab) as a system")
    o.add_argument("--predictions", required=True)
    o.add_argument("--results", required=True, help="runner output JSONL")
    o.add_argument("--system", required=True, help="name of the new system, e.g. open_zero_shot or open_zero_shot_retrieval")
    o.add_argument("--task", help="only runner lines with this task (zs or zsr)")
    o.add_argument("--strict-only", action="store_true", help="sensitivity row: no lenient fallback (registered 13 Nov 2026)")
    o.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--predictions", required=True)
    m.add_argument("--baseline", action="append", required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "merge":
        if Path(a.out).resolve() == Path(a.predictions).resolve():
            print("refusing to overwrite the predictions file")
            return 2
        out = merge(json.loads(Path(a.predictions).read_text(encoding="utf-8")), [json.loads(Path(b).read_text(encoding="utf-8")) for b in a.baseline])
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {a.out}: systems {sorted(out['predictions'])}")
        return 0
    if a.cmd == "import_open":
        doc = json.loads(Path(a.predictions).read_text(encoding="utf-8"))
        replies = {**read_runner_failures(a.results, a.task), **read_runner_results(a.results, a.task)}      # a finished reply always wins over a failed attempt
        preds = open_model_predictions(doc, replies, lenient=not a.strict_only)
        n = len(preds)
        answered = [(c["y"], p["claimant_prevailed_ai"]) for c, p in zip(doc["cases"], preds) if isinstance(p["claimant_prevailed_ai"], bool)]
        res = {"system": a.system, "n": n, "coverage": len(answered) / n if n else None, "accuracy_all_abstain_wrong": sum(1 for y, x in answered if x == y) / n if n else None,
               "parse_counts": {k: sum(1 for p in preds if p.get("parse") == k) for k in ("strict", "lenient")}, "abstained": sum(1 for p in preds if p.get("abstained")),
               "lenient_fallback": not a.strict_only}
        Path(a.out).write_text(json.dumps({"system": a.system, "case_ids": [c["case_id"] for c in doc["cases"]], "predictions": {a.system: preds}, "summary": res}, indent=1), encoding="utf-8")
        print(json.dumps(res))
        return 0
    doc = json.loads(Path(a.predictions).read_text(encoding="utf-8"))
    raw = _load_raw_cases(a.cases)
    fn = procedure_only_predictions if a.cmd == "procedure_only" else metadata_length_predictions
    preds = fn(doc, raw)
    ans = [(c["y"], p["claimant_prevailed_ai"]) for c, p in zip(doc["cases"], preds)]
    n = len(ans)
    res = {"system": a.cmd, "n": n, "coverage": sum(isinstance(x, bool) for _, x in ans) / n, "accuracy_all_abstain_wrong": sum(1 for y, x in ans if x == y) / n}
    Path(a.out).write_text(json.dumps({"system": a.cmd, "case_ids": [c["case_id"] for c in doc["cases"]], "predictions": {a.cmd: preds}, "summary": res}, indent=1), encoding="utf-8")
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
