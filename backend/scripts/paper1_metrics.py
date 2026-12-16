"""Metrics for the Paper-1 evaluation, one place, tested against hand-computed values.

Convention: positive class = "claimant prevailed". Inputs are booleans (true winner, predicted winner). Every system is reported with the SAME columns so none can look better
by being measured differently: n, base rate (share of claimant wins, printed beside accuracy), accuracy, balanced accuracy, MCC, per-class F1, recalls.
Intervals are percentile bootstrap over cases. Paired comparisons use the exact McNemar test on discordant pairs and a paired bootstrap for the difference; a family of
comparisons is corrected with Holm. Equivalence uses TOST with a margin fixed in advance.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence


def confusion(y: Sequence[bool], p: Sequence[bool]) -> tuple[int, int, int, int]:
    tp = sum(1 for a, b in zip(y, p) if a and b)
    fn = sum(1 for a, b in zip(y, p) if a and not b)
    fp = sum(1 for a, b in zip(y, p) if not a and b)
    tn = sum(1 for a, b in zip(y, p) if not a and not b)
    return tp, fn, fp, tn


def _div(a: float, b: float) -> float | None:
    return None if b == 0 else a / b


def f1(tp: int, fp: int, fn: int) -> float | None:
    return _div(2 * tp, 2 * tp + fp + fn)


def metrics(y: Sequence[bool], p: Sequence[bool]) -> dict:
    tp, fn, fp, tn = confusion(y, p)
    n = tp + fn + fp + tn
    crec, rrec = _div(tp, tp + fn), _div(tn, tn + fp)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    f1c, f1r = f1(tp, fp, fn), f1(tn, fn, fp)
    return {
        "n": n, "base_rate_claimant": _div(tp + fn, n), "accuracy": _div(tp + tn, n),
        "balanced_accuracy": (crec + rrec) / 2 if crec is not None and rrec is not None else None,
        "mcc": None if den == 0 else (tp * tn - fp * fn) / den,
        "f1_claimant": f1c, "f1_respondent": f1r, "macro_f1": (f1c + f1r) / 2 if f1c is not None and f1r is not None else None,
        "claimant_recall": crec, "respondent_recall": rrec, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
    }


FAST_N = 3000        # above this many cases the bootstrap uses numpy (same percentile method, different random stream); below it the original pure-Python code runs unchanged


def _fast_bootstrap_stat(y, p, stat: str, reps: int, seed: int, chunk: int = 100) -> list[float]:
    import numpy as np

    yb, pb = np.asarray(y, dtype=bool), np.asarray(p, dtype=bool)
    n, rng, out = len(yb), np.random.default_rng(seed), []
    for start in range(0, reps, chunk):
        idx = rng.integers(0, n, size=(min(chunk, reps - start), n))
        Y, P = yb[idx], pb[idx]
        tp, fn = (Y & P).sum(1), (Y & ~P).sum(1)
        fp, tn = (~Y & P).sum(1), (~Y & ~P).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            if stat == "accuracy":
                v = (tp + tn) / n
            elif stat == "balanced_accuracy":
                v = (tp / (tp + fn) + tn / (tn + fp)) / 2
            elif stat == "mcc":
                den = np.sqrt((tp + fp).astype(float) * (tp + fn) * (tn + fp) * (tn + fn))
                v = (tp * tn - fp * fn) / den
            else:
                raise ValueError(stat)
        out.extend(float(x) for x in v if np.isfinite(x))
    return out


def bootstrap_ci(y: Sequence[bool], p: Sequence[bool], stat: str = "balanced_accuracy", reps: int = 2000, seed: int = 11) -> tuple[float, float] | None:
    n = len(y)
    if n == 0:
        return None
    if n > FAST_N and stat in ("accuracy", "balanced_accuracy", "mcc"):
        vals = sorted(_fast_bootstrap_stat(y, p, stat, reps, seed))
        if len(vals) < reps * 0.5:
            return None
        return vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        v = metrics([y[i] for i in idx], [p[i] for i in idx])[stat]
        if v is not None:
            vals.append(v)
    if len(vals) < reps * 0.5:
        return None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p from the discordant counts (b = A right/B wrong, c = A wrong/B right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_mcnemar(y: Sequence[bool], pa: Sequence[bool], pb: Sequence[bool]) -> dict:
    b = sum(1 for t, a, c in zip(y, pa, pb) if a == t and c != t)
    c_ = sum(1 for t, a, c in zip(y, pa, pb) if a != t and c == t)
    return {"a_right_b_wrong": b, "a_wrong_b_right": c_, "p": mcnemar_exact(b, c_)}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def paired_diff_ci(correct_a: Sequence[bool], correct_b: Sequence[bool], level: float = 0.95, reps: int = 4000, seed: int = 11) -> dict:
    """Difference in accuracy (B minus A) on the same cases with a paired percentile bootstrap interval at `level`."""
    n = len(correct_a)
    d = [int(b) - int(a) for a, b in zip(correct_a, correct_b)]
    if n > FAST_N:
        import numpy as np

        da, rng, ms = np.asarray(d, dtype=np.int8), np.random.default_rng(seed), []
        for start in range(0, reps, 100):
            ms.extend(float(x) for x in da[rng.integers(0, n, size=(min(100, reps - start), n))].mean(axis=1))
        means = sorted(ms)
    else:
        rng = random.Random(seed)
        means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    lo_i, hi_i = int((1 - level) / 2 * reps), min(reps - 1, int((1 + level) / 2 * reps))
    return {"n": n, "diff": sum(d) / n, "lo": means[lo_i], "hi": means[hi_i], "level": level}


def tost_equivalence(correct_a: Sequence[bool], correct_b: Sequence[bool], margin: float, alpha: float = 0.05, reps: int = 4000, seed: int = 11) -> dict:
    """Two one-sided tests for equivalence of accuracy within +/-margin: equivalent iff the (1 - 2*alpha) paired-bootstrap interval lies inside (-margin, +margin).
    The margin must be fixed BEFORE looking at the data. Failing to establish equivalence is a result, not an error."""
    ci = paired_diff_ci(correct_a, correct_b, level=1 - 2 * alpha, reps=reps, seed=seed)
    ci["margin"] = margin
    ci["equivalent"] = bool(ci["lo"] > -margin and ci["hi"] < margin)
    return ci


# ---- confidence / calibration ----
def brier(conf: Sequence[float], correct: Sequence[bool]) -> float:
    return sum((c - int(k)) ** 2 for c, k in zip(conf, correct)) / len(conf)


def ece(conf: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    """Expected calibration error with equal-width bins: weighted mean |accuracy - mean confidence| per bin."""
    n, total = len(conf), 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
        if idx:
            total += len(idx) / n * abs(sum(int(correct[i]) for i in idx) / len(idx) - sum(conf[i] for i in idx) / len(idx))
    return total


def risk_coverage(conf: Sequence[float], correct: Sequence[bool], points: int = 20) -> list[dict]:
    """Risk (error rate) among the `coverage` most-confident cases, for evenly spaced coverages from 1/points to 1."""
    order = sorted(range(len(conf)), key=lambda i: -conf[i])
    out = []
    for j in range(1, points + 1):
        k = max(1, round(j / points * len(order)))
        errs = sum(1 for i in order[:k] if not correct[i])
        out.append({"coverage": k / len(order), "risk": errs / k, "n": k})
    return out


def subgroup_table(rows: list[dict], key: str, min_n: int = 50) -> list[dict]:
    """Metrics per subgroup. Groups with n < min_n are flagged `descriptive_only`: reported, not interpreted."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(r.get(key), []).append(r)
    out = []
    for g, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        m = metrics([r["y"] for r in rs], [r["p"] for r in rs])
        out.append({key: g, **m, "descriptive_only": len(rs) < min_n})
    return out
