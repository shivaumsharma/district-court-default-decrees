"""Paper 1 statistics for the registered analysis (prepared; runs on any predictions.json with y, ending, court and per-system predictions).

  PRIMARY ENDPOINT (one): MCC on the CONTESTED cases of the test split (ending tag decreed or dismissed), the best LLM system minus the ending-aware rule, paired, 95% interval and p from a percentile
  bootstrap that resamples CLUSTERS (court establishment; fallback district, then state: the level used is recorded). A missing answer counts as the opposite of the real winner. "Best LLM" is fixed from the DEV
  split (highest contested MCC among the registered LLM systems) and named in the registration before the test run.

  HOLM FAMILY (explicit, tested only after the primary endpoint, contested test set, exact McNemar on per-case correctness, Holm step-down at alpha 0.05, six hypotheses):
    H1 best LLM vs always-claimant     H2 best LLM vs TF-IDF + LR      H3 best LLM vs procedure-only model
    H4 best LLM vs retrieval-only      H5 best LLM vs metadata/length  H6 System D (gate-off pipeline) vs best single-call LLM
  Everything else (subgroups, risk-coverage, leakage variants, relief, secondary outcomes) is descriptive: intervals, no claims of significance.

  Also here: Cohen's kappa with Gwet's AC1 and PABAK (kappa collapses under skewed marginals), and prediction-powered inference in STRATIFIED form for a labelled sample that was oversampled by stratum.
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict

sys.path.insert(0, ".")

LLM_CANDIDATES = ["llm_zero_shot", "llm_zero_shot_retrieval", "llm_pipeline_gate_off"]
PRIMARY_COMPARATOR = "ending_aware_rule"
HOLM_FAMILY = [("best_llm", "always_claimant"), ("best_llm", "tfidf_lr"), ("best_llm", "procedure_only"), ("best_llm", "retrieval_top1"), ("best_llm", "metadata_length"),
               ("llm_pipeline_gate_off", "best_llm")]
CONTESTED = ("decreed", "dismissed")


# ------------------------------------------------------------------ data helpers
def wrong_if_missing(y: list[bool], preds: list) -> list[bool]:
    """A missing, non-boolean or escalated answer becomes the opposite of the real winner (accuracy and MCC over ALL cases)."""
    out = []
    for yy, p in zip(y, preds):
        a = p.get("claimant_prevailed_ai") if isinstance(p, dict) else None
        out.append(a if isinstance(a, bool) else (not yy))
    return out


def cluster_ids(cases: list[dict], min_clusters: int = 10) -> tuple[list[str], str]:
    """Court establishment (`court`), else district, else state; the first level with at least `min_clusters` distinct values and no missing value is used. Returns (cluster per case, level name)."""
    for level in ("court", "district", "state"):
        vals = [c.get(level) for c in cases]
        if all(v not in (None, "") for v in vals) and len(set(vals)) >= min_clusters:
            return [str(v) for v in vals], level
    return [str(i) for i in range(len(cases))], "case (no cluster level with enough clusters: ordinary case bootstrap)"


def _counts(y, p):
    tp = sum(1 for a, b in zip(y, p) if a and b)
    fn = sum(1 for a, b in zip(y, p) if a and not b)
    fp = sum(1 for a, b in zip(y, p) if not a and b)
    tn = sum(1 for a, b in zip(y, p) if not a and not b)
    return tp, fn, fp, tn


def _mcc(tp, fn, fp, tn):
    den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den                # MCC of a constant predictor is defined as 0 here (it carries no information)


# ------------------------------------------------------------------ clustered paired bootstrap of an MCC difference
def clustered_mcc_diff(y: list[bool], pa: list[bool], pb: list[bool], clusters: list[str], reps: int = 4000, seed: int = 11, alpha: float = 0.05) -> dict:
    """MCC(a) - MCC(b), paired. Resamples whole clusters with replacement; per-cluster confusion counts make each replicate a sum. p = two-sided bootstrap p (2 x the smaller tail, floored at 1/(reps+1))."""
    import numpy as np

    groups = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    keys = sorted(groups)
    A = np.array([_counts([y[i] for i in groups[k]], [pa[i] for i in groups[k]]) for k in keys], dtype=float)
    B = np.array([_counts([y[i] for i in groups[k]], [pb[i] for i in groups[k]]) for k in keys], dtype=float)
    obs = _mcc(*map(int, A.sum(0))) - _mcc(*map(int, B.sum(0)))
    rng = np.random.default_rng(seed)
    g = len(keys)
    idx = rng.integers(0, g, size=(reps, g))
    sa, sb = A[idx].sum(1), B[idx].sum(1)

    def mcc_v(s):
        tp, fn, fp, tn = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return np.where(den == 0, 0.0, (tp * tn - fp * fn) / np.where(den == 0, 1, den))

    d = mcc_v(sa) - mcc_v(sb)
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = min(1.0, 2 * min(float((d <= 0).mean()), float((d >= 0).mean())))
    return {"mcc_a": _mcc(*map(int, A.sum(0))), "mcc_b": _mcc(*map(int, B.sum(0))), "diff": obs, "ci95": [float(lo), float(hi)], "p_two_sided": max(p, 1 / (reps + 1)), "clusters": g, "reps": reps}


# ------------------------------------------------------------------ primary endpoint and Holm family
def contested_view(data: dict) -> dict:
    keep = [i for i, c in enumerate(data["cases"]) if c.get("ending") in CONTESTED]
    return {**data, "cases": [data["cases"][i] for i in keep], "predictions": {k: [v[i] for i in keep] for k, v in data["predictions"].items()}}


def select_best_llm(dev: dict, candidates: list[str] | None = None) -> dict:
    """Highest contested MCC on the DEV data among the registered LLM systems (ties: list order). To be run on dev and the NAME written into the registration before the test run."""
    d = contested_view(dev)
    y = [c["y"] for c in d["cases"]]
    scores = {}
    for s in candidates or LLM_CANDIDATES:
        if s in d["predictions"]:
            scores[s] = _mcc(*_counts(y, wrong_if_missing(y, d["predictions"][s])))
    if not scores:
        return {"best": None, "scores": {}}
    return {"best": max(scores, key=lambda k: (scores[k], -list(scores).index(k))), "scores": scores, "n_contested": len(y)}


def primary_endpoint(data: dict, best_llm: str, comparator: str = PRIMARY_COMPARATOR, reps: int = 4000, seed: int = 11) -> dict:
    d = contested_view(data)
    if best_llm not in d["predictions"] or comparator not in d["predictions"] or not d["cases"]:
        return {"available": False, "reason": f"need {best_llm} and {comparator} on contested cases"}
    y = [c["y"] for c in d["cases"]]
    cl, level = cluster_ids(d["cases"])
    r = clustered_mcc_diff(y, wrong_if_missing(y, d["predictions"][best_llm]), wrong_if_missing(y, d["predictions"][comparator]), cl, reps, seed)
    return {"available": True, "best_llm": best_llm, "comparator": comparator, "cluster_level": level, "n_contested": len(y), **r}


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    order = sorted(pvals, key=lambda k: pvals[k])
    m, out, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        adj = min(1.0, (m - i) * pvals[k])
        running = max(running, adj)
        out[k] = {"p": pvals[k], "holm_p": running, "reject": running < alpha}
    return out


def holm_family(data: dict, best_llm: str, family=HOLM_FAMILY) -> dict:
    d = contested_view(data)
    y = [c["y"] for c in d["cases"]]
    pvals, rows = {}, {}
    for a, b in family:
        a = best_llm if a == "best_llm" else a
        b = best_llm if b == "best_llm" else b
        key = f"{a} vs {b}"
        if a not in d["predictions"] or b not in d["predictions"] or not y:
            rows[key] = {"available": False}
            continue
        ca = [p == yy for p, yy in zip(wrong_if_missing(y, d["predictions"][a]), y)]
        cb = [p == yy for p, yy in zip(wrong_if_missing(y, d["predictions"][b]), y)]
        bb, cc = sum(1 for u, v in zip(ca, cb) if u and not v), sum(1 for u, v in zip(ca, cb) if v and not u)
        pvals[key] = exact_mcnemar(bb, cc)
        rows[key] = {"available": True, "a_only_correct": bb, "b_only_correct": cc, "acc_a": sum(ca) / len(ca), "acc_b": sum(cb) / len(cb)}
    for k, v in holm(pvals).items():
        rows[k].update(v)
    return {"family_size_planned": len(family), "tested": len(pvals), "alpha": 0.05, "rows": rows,
            "note": "Holm is applied over the hypotheses actually available; a hypothesis whose baseline did not run is reported unavailable, not dropped silently"}


# ------------------------------------------------------------------ agreement statistics
def agreement_stats(pairs: list[tuple]) -> dict:
    """Two raters, any categories. Cohen's kappa, Gwet's AC1 and PABAK beside raw agreement (kappa is unstable when one category dominates)."""
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    cats = sorted({x for p in pairs for x in p}, key=str)
    k = len(cats)
    po = sum(a == b for a, b in pairs) / n
    pa = {c: sum(1 for a, _ in pairs if a == c) / n for c in cats}
    pb = {c: sum(1 for _, b in pairs if b == c) / n for c in cats}
    pe_k = sum(pa[c] * pb[c] for c in cats)
    kappa = None if pe_k >= 1 else (po - pe_k) / (1 - pe_k)
    pi = {c: (pa[c] + pb[c]) / 2 for c in cats}
    pe_g = sum(pi[c] * (1 - pi[c]) for c in cats) / (k - 1) if k > 1 else 1.0
    ac1 = None if pe_g >= 1 else (po - pe_g) / (1 - pe_g)
    pabak = (k * po - 1) / (k - 1) if k > 1 else None
    return {"n": n, "raw_agreement": po, "kappa": kappa, "gwet_ac1": ac1, "pabak": pabak, "categories": k}


# ------------------------------------------------------------------ stratified prediction-powered inference
def stratified_ppi_mean(strata: list[dict], z: float = 1.96) -> dict:
    """Estimate a population mean of Y (e.g. judge accuracy against a human label) from model outputs f on ALL cases plus human labels on an OVERSAMPLED labelled sample.
    strata: [{"N": population size of the stratum, "f_mean": mean of f over all N cases, "f_var": variance of f over the N cases, "labelled": [(y, f), ...]}].
    theta = sum_h W_h (f_mean_h + mean_lab(y - f)); var = sum_h W_h^2 (Var_lab(y - f) / n_h + f_var_h / N_h). Weights W_h = N_h / N, NOT n_h / n, so oversampling does not bias the estimate.
    Also returned: the classical stratified estimate that ignores f (labelled data only), for the width comparison."""
    Ntot = sum(s["N"] for s in strata)
    theta = var = th_c = var_c = 0.0
    for s in strata:
        lab = s["labelled"]
        n = len(lab)
        if n < 2:
            raise ValueError("every stratum needs at least 2 labelled cases")
        w = s["N"] / Ntot
        res = [yy - ff for yy, ff in lab]
        m = sum(res) / n
        v = sum((r - m) ** 2 for r in res) / (n - 1)
        ys = [yy for yy, _ in lab]
        my = sum(ys) / n
        vy = sum((a - my) ** 2 for a in ys) / (n - 1)
        theta += w * (s["f_mean"] + m)
        var += w * w * (v / n + s["f_var"] / s["N"])
        th_c += w * my
        var_c += w * w * vy / n
    se, se_c = math.sqrt(var), math.sqrt(var_c)
    return {"theta": theta, "se": se, "ci95": [theta - z * se, theta + z * se], "labelled_only": {"theta": th_c, "se": se_c, "ci95": [th_c - z * se_c, th_c + z * se_c]},
            "ci_width_ratio_ppi_over_labelled_only": se / se_c if se_c else None, "n_labelled": sum(len(s["labelled"]) for s in strata), "N": Ntot}
