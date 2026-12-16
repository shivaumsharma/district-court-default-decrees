"""D6 of the overnight plan (definitions logged in docs/paper/PREREGISTRATION.md, 24 Nov 2026 01:00 entry, BEFORE this code ran). DEV ONLY; no test case; prompts, thresholds and retrieval are NOT tuned.

  auroc   D6a: AUROC of the C+H2 claimant-win probability (full-dev run, data_cache/paper1/bundle_full/checkpoint.jsonl) against the out-of-fold case-type LR score, on all contested rows
          and on the fully contested subset, court-cluster bootstrap (1,000 replicates, seed 11). Passes if on fully contested the C+H2 AUROC exceeds the case-type AUROC with a paired 95% interval above zero.
  rerun   D6b: the same C+H2 prompts rerun once on a seeded random 600 fully contested rows (cap Rs 50): flip rate of the yes/no answer and mean absolute change of the probability.
  swap    D6c: on a seeded random 400 fully contested rows (cap Rs 30): a LABEL swap (ask for the probability that the RESPONDENT prevails) and a ROLE swap (plaintiff/defendant and
          claimant/respondent exchanged in the input and the reference rate inverted): consistency and flip rates.
  gate    D6d (only if D6a passes): answer only when the probability is at least t or at most 1 - t, t fixed so that training-fold coverage is 80%; coverage, answered-only MCC and accuracy.

Run (from backend/):  python -m scripts.paper1_d6 auroc | rerun --go | swap --go | rerun-eval | swap-eval | gate
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import scripts.paper1_review_fixes as rf  # noqa: E402
from scripts import paper1_bundle as pb  # noqa: E402
from scripts.paper1_bundle_posthoc import Boot, ci, mcc1  # noqa: E402

DATA, OUT = rf.DATA, rf.OUT
FULL = DATA / "paper1" / "bundle_full"
D6 = DATA / "paper1" / "d6"
SEED = 20261124


def load_probs() -> dict:
    ck = {}
    for x in (FULL / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines():
        if x.strip():
            r = json.loads(x)
            if r["system"] == "C" and isinstance(r.get("pred"), dict) and "claimant_win_probability" in r["pred"]:
                ck[r["case_id"]] = r["pred"]
    return ck


def fully_contested_ids() -> set:
    return {k for k, r in json.loads((OUT / "fully_contested.json").read_text(encoding="utf-8"))["cases"].items() if r["kept"]}


def auc_weighted(y, s, w):
    """Weighted AUROC (ties count 1/2) by sorting once."""
    o = np.argsort(s, kind="mergesort")
    y, s, w = y[o], s[o], w[o]
    pos_w, neg_w = (w * y).sum(), (w * ~y).sum()
    if pos_w == 0 or neg_w == 0:
        return float("nan")
    uniq, start = np.unique(s, return_index=True)
    neg_below = 0.0
    num = 0.0
    bounds = list(start) + [len(s)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        gp, gn = (w[a:b] * y[a:b]).sum(), (w[a:b] * ~y[a:b]).sum()
        num += gp * (neg_below + 0.5 * gn)
        neg_below += gn
    return num / (pos_w * neg_w)


def boot_auc(y, s, courts, reps=1000, seed=11):
    ucl = sorted(set(courts))
    ix = {c: i for i, c in enumerate(ucl)}
    cl = np.array([ix[c] for c in courts])
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        cnt = np.bincount(rng.integers(0, len(ucl), size=len(ucl)), minlength=len(ucl)).astype(float)
        out.append(auc_weighted(y, s, cnt[cl]))
    return np.array(out)


def casetype_scores(con, folds, category_source: str = "pre_decision"):
    """Case-type LR probabilities (AUROC use). CT1 (26 Nov 2026): default category_source='pre_decision' = each held-out row's category is the out-of-fold PREDICTED category (paper1_supervised.pre_decision_categories)
    while training rows keep their LLM categories; 'llm' is the earlier definition (own LLM category), kept for the side-by-side only."""
    from scripts import paper1_supervised as sup
    from sklearn.linear_model import LogisticRegression

    cats = sorted({(r.get("category") or "?") for r in con})
    X = np.array([[1.0 if (r.get("category") or "?") == c else 0.0 for c in cats] for r in con])
    if category_source == "llm":
        Xt = X
    else:
        pc = sup.pre_decision_categories(con, folds)
        Xt = np.array([[1.0 if pc[r["case_id"]] == c else 0.0 for c in cats] for r in con])
    y = np.array([r["y"] for r in con], bool)
    s = np.zeros(len(con))
    for f in sorted(set(folds)):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr], y[tr])
        s[te] = m.predict_proba(Xt[te])[:, 1]
    return s


def cmd_auroc() -> dict:
    v, ctx = rf.load_view("v1")
    folds = np.array(ctx["folds"])
    idx = [i for i, r in enumerate(v) if r["ending"] in rf.an.CONTESTED]
    con = [v[i] for i in idx]
    ct = casetype_scores(con, folds[idx])
    probs = load_probs()
    fc = fully_contested_ids()
    res = {"rows_with_probability": sum(r["case_id"] in probs for r in con), "of_contested": len(con), "sets": {}}
    for name, keep in (("all contested", lambda r: True), ("fully contested", lambda r: r["case_id"] in fc)):
        ii = [i for i, r in enumerate(con) if keep(r) and r["case_id"] in probs]
        y = np.array([con[i]["y"] for i in ii], bool)
        s_llm = np.array([probs[con[i]["case_id"]]["claimant_win_probability"] for i in ii])
        s_ct = ct[ii]
        courts = [con[i]["court"] for i in ii]
        b1, b2 = boot_auc(y, s_llm, courts), boot_auc(y, s_ct, courts)
        res["sets"][name] = {"n": len(ii), "claimant_rate": float(y.mean()), "auroc_C+H2_probability": float(auc_weighted(y, s_llm, np.ones(len(y)))), "ci95_C+H2": ci(b1),
                             "auroc_case_type_LR": float(auc_weighted(y, s_ct, np.ones(len(y)))), "ci95_case_type": ci(b2), "difference": float(auc_weighted(y, s_llm, np.ones(len(y))) - auc_weighted(y, s_ct, np.ones(len(y)))), "difference_ci95": ci(b1 - b2)}
    d = res["sets"].get("fully contested", {})
    res["D6a_passes"] = bool(d and d["difference_ci95"][0] > 0)
    (D6 / "auroc.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return res


def ids_for(n: int, salt: str) -> list[str]:
    fc = sorted(fully_contested_ids())
    reg = set(json.loads((OUT / "registered_view_ids.json").read_text(encoding="utf-8")))
    pool = [i for i in fc if i in reg]
    return sorted(random.Random(f"{SEED}|{salt}").sample(pool, min(n, len(pool))))


def swap_text(t: str) -> str:
    """Exchange the party words throughout (case-preserving): plaintiff<->defendant, claimant<->respondent."""
    pairs = [("plaintiffs", "defendants"), ("plaintiff", "defendant"), ("claimants", "respondents"), ("claimant", "respondent"), ("petitioners", "respondents"), ("petitioner", "respondent")]
    tok = {}
    for i, (a, b) in enumerate(pairs):
        tok[a], tok[b] = f"\x00{i}a\x00", f"\x00{i}b\x00"
    def sub(m):
        w = m.group(0)
        low = w.lower()
        for i, (a, b) in enumerate(pairs):
            if low == a:
                out = b
                break
            if low == b:
                out = a
                break
        else:
            return w
        return out.capitalize() if w[0].isupper() else out
    rx = re.compile(r"\b(?:" + "|".join(sorted({x for p in pairs for x in p}, key=len, reverse=True)) + r")\b", re.I)
    return rx.sub(sub, t)


def prompt_variant(kind: str, case, prior, ext) -> tuple[str, str]:
    from scripts import paper1_second_run as sr

    xc = sr.x_case(case, ext[case["case_id"]])
    text, amount = xc["case_description"], xc["_x_amount"]
    base = pb.bundle_prompt(text, amount, prior, None)
    system = sr.system_prompt(True)
    if kind == "label":
        base = base.replace(pb.SPEC, '{"respondent_prevails": <true|false>, "respondent_win_probability": <number from 0 to 1: your probability that the respondent prevails>, "reason": "<=25 words"}')
        base = base.replace('"claimant_prevails" is true if the court should rule for the claimant (whoever brought the claim), and false if it should rule for the respondent.',
                            '"respondent_prevails" is true if the court should rule for the respondent (the party defending the claim), and false if it should rule for the claimant (whoever brought the claim).')
    elif kind == "role":
        sw = dict(prior, claimant_rate=1 - prior["claimant_rate"])
        base = pb.bundle_prompt(swap_text(text), amount, sw, None)
    return base, system


def run_calls(ids, kind, out_dir: Path, max_inr: float, go: bool):
    from scripts import eval_models
    from scripts import paper1_district_dev as dd
    from scripts import paper1_second_run as sr

    if go:
        os.environ["DIGINYAYA_LLM_PROVIDER"] = "sarvam"
        eval_models.pin(use_llm=True)
        from app import llm
        gen = llm.generate_json
    else:
        os.environ["DIGINYAYA_LLM_PROVIDER"] = "mock"
        gen = lambda p, **k: {"claimant_prevails": True, "claimant_win_probability": 0.6, "respondent_prevails": False, "respondent_win_probability": 0.4, "reason": "stub"}  # noqa: E731
        from app import llm
    os.environ["DIGINYAYA_DB"] = str(Path(tempfile.gettempdir()) / "diginyaya_d6.db")
    sr.setup_retrieval()
    from app import db
    db.init_db()
    run, ext, pri = pb.load_subset_cases(str(OUT / ("_d6_ids_" + kind + ".json")))
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = dd.Checkpoint(out_dir / "checkpoint.jsonl")
    os.environ["DIGINYAYA_USE_LLM"] = "1" if go else "0"

    def one(c):
        prompt, system = prompt_variant("claimant" if kind == "rerun" else kind, c, pri[c["case_id"]], ext)
        for a in range(3):
            got = gen(prompt, system=system, max_tokens=2000, temperature=0.0, model=eval_models.pipeline_model())
            if kind == "label":
                p, b = (got or {}).get("respondent_win_probability"), (got or {}).get("respondent_prevails")
            else:
                p, b = (got or {}).get("claimant_win_probability"), (got or {}).get("claimant_prevails")
            try:
                p = float(p)
            except (TypeError, ValueError):
                p = None
            if isinstance(b, bool) and p is not None and 0 <= p <= 1:
                return {"answer": b, "probability": p}
            if a < 2:
                time.sleep(35)        # bug fix 24 Nov: wait between attempts, as paper1_bundle.decide does (the API circuit breaker opens after 3 quick failures)
        return None
    usage = dd.run_system(kind, run, one, ck, 5, llm, log_every=50 if go else 2, retry_rounds=3 if go else 0)
    print(kind, usage["counts"], "cost", usage.get("cost_inr_excl_gst"))
    return usage


def _load_ck(path: Path) -> dict:
    out = {}
    if path.exists():
        for x in path.read_text(encoding="utf-8").splitlines():
            if x.strip():
                r = json.loads(x)
                if isinstance(r.get("pred"), dict):
                    out[r["case_id"]] = r["pred"]
    return out


def cmd_eval() -> dict:
    orig = load_probs()
    v, _ctx = rf.load_view("v1")
    y = {r["case_id"]: bool(r["y"]) for r in v}
    crt = {r["case_id"]: r["court"] for r in v}
    res = {}
    rr = _load_ck(D6 / "rerun" / "checkpoint.jsonl")
    ids = [k for k in rr if k in orig]
    if ids:
        flips = [rr[k]["answer"] != orig[k]["claimant_prevailed_ai"] for k in ids]
        dp = [abs(rr[k]["probability"] - orig[k]["claimant_win_probability"]) for k in ids]
        planned = json.loads((OUT / "_d6_ids_rerun.json").read_text(encoding="utf-8")) if (OUT / "_d6_ids_rerun.json").exists() else []
        res["D6b_rerun"] = {"planned": len(planned), "answered_both_times": len(ids), "answer_flip_rate": float(np.mean(flips)), "mean_abs_probability_change": float(np.mean(dp)),
                            "share_with_probability_change_over_0.1": float(np.mean([d > 0.1 for d in dp])), "mean_probability_first": float(np.mean([orig[k]["claimant_win_probability"] for k in ids]))}
    for kind in ("label", "role"):
        sw = _load_ck(D6 / kind / "checkpoint.jsonl")
        ids = [k for k in sw if k in orig]
        if not ids:
            continue
        p0 = np.array([orig[k]["claimant_win_probability"] for k in ids])
        b0 = np.array([orig[k]["claimant_prevailed_ai"] for k in ids])
        p1 = np.array([sw[k]["probability"] for k in ids])
        b1 = np.array([sw[k]["answer"] for k in ids])
        yy = np.array([y[k] for k in ids])
        mapped_back = ~b1                                    # both swaps ask the opposite question, so a consistent answer is the negation
        d = {"n": len(ids), "mean_abs_deviation_from_consistency": float(np.mean(np.abs(p1 - (1 - p0)))), "answer_consistent_share": float(np.mean(b1 == ~b0)),
             "mean_of_p_orig_plus_p_swapped_minus_1 (positive = the model leans to the claimant side whichever way it is asked)": float(np.mean(p0 + p1 - 1)),
             "mcc_original_answers_on_these_rows": mcc1(yy, b0), "mcc_swapped_answers_mapped_back": mcc1(yy, mapped_back)}
        bt = Boot([crt[k] for k in ids])
        m0, m1 = bt.mcc(yy, b0), bt.mcc(yy, mapped_back)
        d["mcc_original_ci95"], d["mcc_swapped_mapped_back_ci95"], d["mcc_difference_swapped_minus_original"], d["mcc_difference_ci95"] = ci(m0), ci(m1), mcc1(yy, mapped_back) - mcc1(yy, b0), ci(m1 - m0)
        res[f"D6c_{kind}_swap"] = d
    (D6 / "d6_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = ["# D6b and D6c (DEV; sarvam-105b; frozen C+H2 prompt; nothing tuned)", ""]
    for k, d in res.items():
        L += [f"## {k}", ""] + [f"* {a}: {b:.3f}" if isinstance(b, float) else f"* {a}: {b}" if not isinstance(b, (list, tuple)) else f"* {a}: {b[0]:+.3f} to {b[1]:+.3f}" for a, b in d.items()] + [""]
    text = "\n".join(L) + "\n"
    (D6 / "D6_RESULTS.md").write_text(text, encoding="utf-8")
    print(text)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["auroc", "rerun", "swap", "eval", "gate"])
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    D6.mkdir(parents=True, exist_ok=True)
    if a.cmd == "auroc":
        cmd_auroc()
    elif a.cmd == "rerun":
        json.dump(ids_for(600, "rerun"), open(OUT / "_d6_ids_rerun.json", "w"))
        run_calls(None, "rerun", D6 / "rerun", 50.0, a.go)
    elif a.cmd == "eval":
        cmd_eval()
    elif a.cmd == "swap":
        ids = ids_for(400, "swap")
        json.dump(ids, open(OUT / "_d6_ids_label.json", "w"))
        json.dump(ids, open(OUT / "_d6_ids_role.json", "w"))
        for kind in ("label", "role"):
            run_calls(None, kind, D6 / kind, 30.0, a.go)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
