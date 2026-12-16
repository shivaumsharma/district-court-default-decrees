"""Analysis of the second district dev run, on the case set registered 13 Nov 2026 (docs/paper/PREREGISTRATION.md, changelog).

Case set: the second run's population (contested under tag v1 or v2 with an extractive input, plus the fixed-seed 2,000 ex parte sample), then the registered
analysis rules for each view: winner task under the tag rule of the view (v1 frozen; v2 shown beside it until the Sample A/R labels choose), dismissed_default
held, compromise/withdrawn/unknown excluded, fact-free filter on (unfiltered as sensitivity). Both input arms use exactly the same cases.
Weights: contested and every fully enumerated case 1; cases of the ex parte sample 1 / inclusion probability (pooled numbers only; contested numbers are unweighted).
A missing answer (escalation, failure, unparsed reply) is entered as the opposite of the real winner. Intervals: percentile bootstrap resampling court clusters
(paper1_stats.clustered_mcc_diff, 4,000 replicates). DEV ONLY. The extractive input is pending-primary (leak audit pending); descriptions stay primary.

  python -m scripts.paper1_second_run_analyze --out data_cache/paper1/second_run/analysis
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")
from scripts import paper1_stats as ps  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data_cache"
TAG_WINNER = {"ex_parte_decreed": True, "decreed": True, "dismissed": False}
CONTESTED = ("decreed", "dismissed")
SECOND = ["x_zs", "x_zsr", "x_zsr_neutral", "x_zsr_at_filing", "x_pipeline_gate_off"]
FIRST = {"first_zsr (description)": "llm_zero_shot_retrieval", "first_pipeline_gated (description)": "llm_pipeline"}
BASE = ["always_claimant", "ending_aware_rule", "tfidf_lr", "stratified_random"]
LABELS = {"x_zs": "zero-shot (extractive)", "x_zsr": "zero-shot + retrieval (extractive)", "x_zsr_neutral": "zsr neutral prompt (extractive)",
          "x_zsr_at_filing": "zsr at filing (extractive)", "x_pipeline_gate_off": "pipeline gate off (extractive)"}


def answer(p) -> bool | None:
    a = p.get("claimant_prevailed_ai") if isinstance(p, dict) else None
    return a if isinstance(a, bool) else None


def metrics(y: list[bool], pred: list, w: list[float] | None = None) -> dict:
    w = w or [1.0] * len(y)
    tp = fn = fp = tn = 0.0
    ans = 0.0
    cl = 0.0
    for yy, p, ww in zip(y, pred, w):
        a = answer(p)
        if a is not None:
            ans += ww
            cl += ww * a
        a = a if a is not None else (not yy)
        if yy and a:
            tp += ww
        elif yy:
            fn += ww
        elif a:
            fp += ww
        else:
            tn += ww
    n = tp + fn + fp + tn
    rec_c = tp / (tp + fn) if tp + fn else None
    rec_r = tn / (tn + fp) if tn + fp else None
    return {"n": len(y), "weighted_n": round(n, 1), "coverage": ans / n if n else None, "accuracy": (tp + tn) / n if n else None,
            "balanced_accuracy": (rec_c + rec_r) / 2 if rec_c is not None and rec_r is not None else None, "mcc": ps._mcc(tp, fn, fp, tn),
            "claimant_recall": rec_c, "respondent_recall": rec_r, "claimant_share_answered": cl / ans if ans else None, "base_rate": (tp + fn) / n if n else None}


def case_type_lr(rows: list[dict], seed: int = 11) -> dict:
    """Registered 14 Nov 2026: class-weighted logistic regression on the one-hot case category only, out-of-fold (5 stratified folds, seed 11) over the given
    winner-task rows, sample weights = the rows' inverse-probability weights. Returns case_id -> {"claimant_prevailed_ai": bool}."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import OneHotEncoder

    cats = np.array([[str(r.get("category"))] for r in rows])
    y = np.array([r["y"] for r in rows])
    w = np.array([r["w"] for r in rows])
    out = np.zeros(len(rows), dtype=bool)
    k = max(2, min(5, int(y.sum()), int((~y).sum())))
    for tr, te in StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(cats, y):
        enc = OneHotEncoder(handle_unknown="ignore").fit(cats[tr])
        m = LogisticRegression(class_weight="balanced", C=1.0, solver="liblinear").fit(enc.transform(cats[tr]), y[tr], sample_weight=w[tr])
        out[te] = m.predict(enc.transform(cats[te]))
    return {r["case_id"]: {"claimant_prevailed_ai": bool(p)} for r, p in zip(rows, out)}


def load(out_dir: Path, second: Path = DATA / "paper1/second_run/predictions.json", local_dir: Path | None = None, local_tasks=("zsr", "zs")):
    from scripts import input_quality as iq
    from scripts import paper1_district_dev as dd
    from scripts.paper1_baselines import open_model_predictions, read_runner_failures, read_runner_results

    sec = json.loads(Path(second).read_text(encoding="utf-8"))
    global SECOND
    SECOND = [k for k in sec["predictions"]]
    fst = json.loads((DATA / "paper1/district_dev_prelim/predictions.json").read_text(encoding="utf-8"))
    fidx = {c["case_id"]: i for i, c in enumerate(fst["cases"])}
    full = {c["case_id"]: c for c in dd.load_dev_district(DATA / "heldout_manifest_all.json", DATA / "eval_judgments_with_signals.json", DATA / "indiankanoon")}
    rows = []
    for i, c in enumerate(sec["cases"]):
        cid = c["case_id"]
        fi = fidx.get(cid)
        r = {**c, "court": (fst["cases"][fi].get("court") if fi is not None else None) or "?", "doc_type": iq.doc_type(iq.doc_text(full[cid])),
             "preds": {k: sec["predictions"][k][i] for k in SECOND}}
        for name, key in FIRST.items():
            r["preds"][name] = fst["predictions"][key][fi] if fi is not None else {"failed": True}
        for b in BASE:
            r["preds"][b] = fst["predictions"][b][fi] if fi is not None else {"failed": True}
        rows.append(r)
    missing_first = sum(1 for c in sec["cases"] if c["case_id"] not in fidx)
    # local open models, lenient parse as registered + strict-only sensitivity: description prompts (open_runs/, contested v1 cases) and v2 extractive prompts
    # (open_runs_x/, contested cases of the registered set); whatever runs exist on disk
    llama = {}
    lens = {}
    for model, short in (("llama3.1_8b", "llama"), ("qwen2.5_7b", "qwen")):
        for folder, task, label in (("open_runs", "zsr", "desc_zsr"), ("open_runs", "zs", "desc_zs"), ("open_runs_x", "x_zsr", "x_zsr"), ("open_runs_x", "x_zs", "x_zs")):
            p = DATA / f"paper1/{folder}/{model}/{task}_dev_contested.jsonl"
            if not p.exists():
                continue
            replies = {**read_runner_failures(str(p), task), **read_runner_results(str(p), task)}
            doc = {"cases": [{"case_id": r["case_id"]} for r in rows if r["case_id"] in replies]}
            for strict in (False, True):
                preds = open_model_predictions(doc, replies, lenient=not strict)
                name = f"{short}_{label}" + ("_strict_only" if strict else "")
                llama[name] = {c["case_id"]: p_ for c, p_ in zip(doc["cases"], preds)}
                lens[name] = dict(Counter(p_.get("parse") or "none" for p_ in preds))
    global LOCAL
    LOCAL = sorted(llama)
    for r in rows:
        for name, d in llama.items():
            r["preds"][name] = d.get(r["case_id"])          # None = case not in that run
    return rows, sec, missing_first, lens


def view(rows: list[dict], rule: str, filt: bool) -> list[dict]:
    out = []
    for r in rows:
        e = r["ending_v1"] if rule == "v1" else r["ending_v2"]
        if e not in TAG_WINNER:
            continue
        if filt and r["doc_type"] != "judgment":
            continue
        w = 1.0 if r["stratum"] == "contested" else 1.0 / r["inclusion_prob"]
        out.append({**r, "ending": e, "y": TAG_WINNER[e], "w": w})
    return out


def fmt(x, pct=True):
    if x is None:
        return "n/a"
    return f"{100 * x:.1f}%" if pct else f"{x:+.3f}" if isinstance(x, float) else str(x)


def analyse(rows: list[dict], rule: str, filt: bool, reps: int) -> dict:
    v = view(rows, rule, filt)
    ct = case_type_lr(v)
    for r in v:
        r["preds"] = {**r["preds"], "case_type_lr": ct[r["case_id"]]}
    con = [r for r in v if r["ending"] in CONTESTED]
    exp = [r for r in v if r["ending"] == "ex_parte_decreed"]
    systems = SECOND + list(FIRST) + BASE + ["case_type_lr"]
    y = [r["y"] for r in con]
    cl = [r["court"] for r in con]
    res = {"rule": rule, "fact_free_filter": filt, "n_contested": len(con), "n_ex_parte_rows": len(exp), "ex_parte_weighted_n": round(sum(r["w"] for r in exp), 1),
           "contested_base_rate": sum(y) / len(y) if y else None, "contested": {}, "pooled_weighted": {}, "ex_parte": {}, "paired": {}, "flag_lean": {}}
    for s in systems:
        m = metrics(y, [r["preds"][s] for r in con])
        boot = ps.clustered_mcc_diff(y, ps.wrong_if_missing(y, [r["preds"][s] for r in con]), [True] * len(y), cl, reps=reps)
        m["mcc_ci95"] = boot["ci95"]
        res["contested"][s] = m
        res["pooled_weighted"][s] = metrics([r["y"] for r in v], [r["preds"][s] for r in v], [r["w"] for r in v])
        res["ex_parte"][s] = metrics([r["y"] for r in exp], [r["preds"][s] for r in exp])
        # within-stratum ("DSE") view: share of the weighted correct answers that comes from ex parte cases
        cor = lambda rs: sum(r["w"] for r in rs if answer(r["preds"][s]) == r["y"])  # noqa: E731
        tot = cor(v)
        res["pooled_weighted"][s]["share_correct_from_ex_parte"] = cor(exp) / tot if tot else None
    have = set(systems)
    pairs = [(a, b) for a, b in [("x_zsr", "first_zsr (description)"), ("x_zs", "first_zsr (description)"), ("x_zsr", "x_zs"), ("x_zsr_neutral", "x_zsr"),
                                 ("x_zsr_at_filing", "x_zsr"), ("x_pipeline_gate_off", "x_zsr"), ("x_pipeline_gate_off", "first_pipeline_gated (description)"),
                                 ("x_zsr", "tfidf_lr"), ("x_zsr", "case_type_lr"), ("first_zsr (description)", "case_type_lr")] if a in have and b in have]
    for a, b in pairs:
        pa, pb = ps.wrong_if_missing(y, [r["preds"][a] for r in con]), ps.wrong_if_missing(y, [r["preds"][b] for r in con])
        d = ps.clustered_mcc_diff(y, pa, pb, cl, reps=reps)
        ra = [p == t for p, t in zip(pa, y)]
        rb = [p == t for p, t in zip(pb, y)]
        b_ = sum(1 for x, z in zip(ra, rb) if x and not z)
        c_ = sum(1 for x, z in zip(ra, rb) if z and not x)
        d.update({"a_right_b_wrong": b_, "b_right_a_wrong": c_, "mcnemar_p": ps.exact_mcnemar(b_, c_), "acc_diff": (sum(ra) - sum(rb)) / len(y)})
        res["paired"][f"{a} - {b}"] = d
    # at-filing drop, contested vs ex parte (S2)
    def acc(rs, s):
        return sum(1 for r in rs if answer(r["preds"][s]) == r["y"]) / len(rs) if rs else None
    if {"x_zsr", "x_zsr_at_filing"} <= have:
        res["s2_at_filing"] = {"contested": {"just_before_judgment": acc(con, "x_zsr"), "at_filing": acc(con, "x_zsr_at_filing")},
                               "ex_parte": {"just_before_judgment": acc(exp, "x_zsr"), "at_filing": acc(exp, "x_zsr_at_filing")}}
    # respondent lean by appearance flag, contested
    for s in [s for s in ("first_zsr (description)", "x_zsr", "x_zsr_neutral", "x_zs", "x_zsr_at_filing", "x_pipeline_gate_off") if s in have]:
        g = {}
        for flag in (True, None, False):
            rs = [r for r in con if r.get("respondent_appeared") is flag]
            ans = [answer(r["preds"][s]) for r in rs]
            ans = [a for a in ans if a is not None]
            g[str(flag)] = {"n": len(rs), "says_respondent": (sum(1 for a in ans if a is False) / len(ans)) if ans else None,
                            "accuracy": acc(rs, s)}
        res["flag_lean"][s] = g
    # best LLM on dev (registered candidates), per arm
    cand_x = {s: res["contested"][s]["mcc"] for s in ("x_zs", "x_zsr", "x_pipeline_gate_off") if s in have}
    res["best_llm_extractive_arm"] = {"best": max(cand_x, key=cand_x.get) if cand_x else None, "scores": cand_x}
    res["best_llm_description_arm"] = {"best": "first_zsr (description)", "scores": {"first_zsr (description)": res["contested"]["first_zsr (description)"]["mcc"]},
                                       "note": "first run has no plain zero-shot and no gate-off pipeline on descriptions; the gated pipeline is not a candidate"}
    # local models on their overlap (contested cases they ran), beside the Sarvam systems on the same cases
    loc = {}
    for name in LOCAL:
        rs = [r for r in con if r["preds"].get(name) is not None]
        if not rs:
            continue
        yy = [r["y"] for r in rs]
        ref = [k for k in (name, "first_zsr (description)", "x_zsr", "x_zs") if k in have or k == name]
        loc[name] = {"n_overlap": len(rs), "refs": ref, **{k: metrics(yy, [r["preds"][k] for r in rs]) for k in ref}}
    res["local_models_overlap"] = loc
    return res


def table(res: dict, block: str, systems: list[str], ci: bool = False) -> list[str]:
    head = "| system | n | coverage | accuracy | balanced acc | MCC" + (" (95% CI, court clusters)" if ci else "") + " | claimant recall | respondent recall | says claimant |"
    L = [head, "|---|---|---|---|---|---|---|---|---|"]
    for s in systems:
        m = res[block][s]
        mcc = f"{m['mcc']:+.3f}" + (f" ({m['mcc_ci95'][0]:+.3f} to {m['mcc_ci95'][1]:+.3f})" if ci and "mcc_ci95" in m else "")
        L.append(f"| {LABELS.get(s, s)} | {m['n']:,}{' (w ' + format(m['weighted_n'], ',.0f') + ')' if block == 'pooled_weighted' else ''} | {fmt(m['coverage'])} | {fmt(m['accuracy'])} | "
                 f"{fmt(m['balanced_accuracy'])} | {mcc} | {fmt(m['claimant_recall'])} | {fmt(m['respondent_recall'])} | {fmt(m['claimant_share_answered'])} |")
    return L


def report(all_res: list[dict], meta: dict) -> str:
    systems = SECOND + list(FIRST) + BASE + ["case_type_lr"]
    L = [f"# {meta['title']}", "", f"**{meta['status']}**", "",
         f"Run population {meta['run_cases']:,} cases ({meta['n_contested_stratum']:,} contested under tag v1 or v2 + {meta['n_ex_parte_stratum']:,} ex parte sample, ex parte weight {meta['ipw']:.4f}). "
         f"First-run predictions found for all but {meta['missing_first']} of them. Local-model parse counts (registered lenient fallback): {meta['lens']}.", ""]
    for res in all_res:
        tag = f"tag rule {res['rule']}, fact-free filter {'ON (primary)' if res['fact_free_filter'] else 'OFF (sensitivity)'}"
        L += [f"## {tag}", "", f"Contested n = {res['n_contested']:,} (claimant base rate {fmt(res['contested_base_rate'])}); ex parte rows {res['n_ex_parte_rows']:,} "
              f"(weighted {res['ex_parte_weighted_n']:,.0f}).", "", "### Contested (unweighted)", ""]
        L += table(res, "contested", systems, ci=True)
        L += ["", "### Pooled, inverse-probability weighted", ""] + table(res, "pooled_weighted", systems)
        L += ["", "### Within-stratum (DSE) view", "", "| system | contested accuracy | contested MCC | ex parte accuracy | share of weighted correct answers from ex parte cases |", "|---|---|---|---|---|"]
        for s in systems:
            L.append(f"| {LABELS.get(s, s)} | {fmt(res['contested'][s]['accuracy'])} | {res['contested'][s]['mcc']:+.3f} | {fmt(res['ex_parte'][s]['accuracy'])} | "
                     f"{fmt(res['pooled_weighted'][s].get('share_correct_from_ex_parte'))} |")
        L.append("")
        L += ["### Paired, contested (MCC difference, court-cluster bootstrap; exact McNemar on per-case correctness; descriptive)", "",
              "| a - b | MCC a | MCC b | diff (95% CI) | boot p | a right, b wrong | b right, a wrong | McNemar p | accuracy diff |", "|---|---|---|---|---|---|---|---|---|"]
        for k, d in res["paired"].items():
            L.append(f"| {k} | {d['mcc_a']:+.3f} | {d['mcc_b']:+.3f} | {d['diff']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}) | {d['p_two_sided']:.4f} | "
                     f"{d['a_right_b_wrong']:,} | {d['b_right_a_wrong']:,} | {d['mcnemar_p']:.4f} | {100 * d['acc_diff']:+.1f} pts |")
        s2 = res.get("s2_at_filing")
        if s2:
            L += ["", f"**S2 at filing (zsr, extractive):** contested accuracy {fmt(s2['contested']['just_before_judgment'])} -> {fmt(s2['contested']['at_filing'])}; "
                  f"ex parte {fmt(s2['ex_parte']['just_before_judgment'])} -> {fmt(s2['ex_parte']['at_filing'])}."]
        L += ["", "### Respondent lean by appearance flag (contested): share of answers 'respondent' / accuracy", "", "| system | flag True | flag unknown | flag False |", "|---|---|---|---|"]
        for s, g in res["flag_lean"].items():
            L.append(f"| {LABELS.get(s, s)} | " + " | ".join(f"{fmt(g[k]['says_respondent'])} / {fmt(g[k]['accuracy'])} (n={g[k]['n']:,})" for k in ("True", "None", "False")) + " |")
        L += ["", f"**Best LLM on dev (registered candidates, contested MCC):** extractive arm {res['best_llm_extractive_arm']['best']} "
              f"({', '.join(f'{k} {v:+.3f}' for k, v in res['best_llm_extractive_arm']['scores'].items())}); description arm {res['best_llm_description_arm']['best']} "
              f"({res['contested']['first_zsr (description)']['mcc']:+.3f}; {res['best_llm_description_arm']['note']}).", ""]
        if res["local_models_overlap"]:
            L += ["### Local open models on their overlap (contested cases each ran), beside the Sarvam systems on the same cases: MCC / accuracy", ""]
            for name, d in res["local_models_overlap"].items():
                L.append(f"* {name} (n = {d['n_overlap']:,}): " + "; ".join(f"{k} {d[k]['mcc']:+.3f} / {fmt(d[k]['accuracy'])}" for k in d["refs"]))
            L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DATA / "paper1/second_run/analysis"))
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--second", default=str(DATA / "paper1/second_run/predictions.json"), help="the run's predictions.json (second_run_v2 for the lean rerun on v2 extracts)")
    ap.add_argument("--title", default="Second district dev run: analysis on the registered case set")
    ap.add_argument("--status", default="DEV ONLY. Description input PRIMARY; cut-rule-v2 extractive input = registered robustness condition (coverage 76.4% on the section 5 "
                                        "denominator; leak audit pending). Ending tags: v1 frozen; v2 shown beside it until the Sample A/R labels choose. Tag-based labels, pending validation.")
    a = ap.parse_args()
    os.environ.pop("SARVAM_API_KEY", None)
    os.environ["DIGINYAYA_USE_LLM"] = "0"
    rows, sec, missing_first, lens = load(Path(a.out), Path(a.second))
    all_res = [analyse(rows, rule, filt, a.reps) for rule, filt in (("v1", True), ("v2", True), ("v1", False), ("v2", False))]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"run_cases": len(rows), "ipw": sec["population"]["ex_parte_ipw_weight"], "missing_first": missing_first, "lens": lens, "title": a.title, "status": a.status,
            "n_contested_stratum": sum(1 for r in rows if r["stratum"] == "contested"), "n_ex_parte_stratum": sum(1 for r in rows if r["stratum"] == "ex_parte")}
    (out / "second_run_analysis.json").write_text(json.dumps({"meta": meta, "views": all_res}, indent=1, default=str), encoding="utf-8")
    (out / "SECOND_RUN_ANALYSIS.md").write_text(report(all_res, meta), encoding="utf-8")
    print(f"wrote {out / 'SECOND_RUN_ANALYSIS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
