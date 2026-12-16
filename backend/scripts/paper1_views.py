"""Escalation breakdown and the three ways of reading pipeline results (used by paper1_analyze; pure functions, no files).

Escalation rate by ending tag, by real winner ("verdict": which side the court found for) and by state, always with n and a 95% Wilson interval, plus the
check the author asked for: do CONTESTED endings (decreed or dismissed) escalate more often than ex parte decrees?

Three views of the staged pipeline (the pipeline abstains when the safety gate escalates a case):
  1. ALL cases, an escalated case counts as wrong (the primary basis of this paper);
  2. ANSWERED cases only, reported with coverage and with the claimant base rate OF THE ANSWERED CASES (answered cases are not a random sample, so the
     accuracy must be read against their own base rate, not the overall one);
  3. against zero-shot on the SAME answered cases (paired exact McNemar and paired bootstrap difference), and zero-shot alone on the cases the pipeline escalated.
"""
from __future__ import annotations

import math
from typing import Sequence

from scripts import paper1_metrics as pm

CONTESTED = {"decreed", "dismissed"}
EX_PARTE = "ex_parte_decreed"


def _ans(p: dict) -> bool | None:
    return p.get("claimant_prevailed_ai") if isinstance(p.get("claimant_prevailed_ai"), bool) else None


def _wrong_if_none(y: Sequence[bool], a: Sequence[bool | None]) -> list[bool]:
    return [(not t) if x is None else x for t, x in zip(y, a)]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(c - h, 0.0), min(c + h, 1.0)


def _group_key(case: dict, key: str) -> str:
    if key == "verdict":
        return "claimant won" if case["y"] else "respondent won"
    v = case.get(key)
    return "n/a" if v in (None, "") else str(v)


def escalation_table(cases: list[dict], preds: list[dict], key: str, min_n: int = 50) -> list[dict]:
    """One row per group: n, escalated, rate, Wilson interval, plus answer-less non-escalations (LLM failures). Groups with n < min_n are marked descriptive."""
    rows: dict[str, dict] = {}
    for c, p in zip(cases, preds):
        r = rows.setdefault(_group_key(c, key), {"group": _group_key(c, key), "n": 0, "escalated": 0, "failed": 0})
        r["n"] += 1
        if p.get("escalated"):
            r["escalated"] += 1
        elif _ans(p) is None:
            r["failed"] += 1
    out = []
    for r in sorted(rows.values(), key=lambda r: -r["n"]):
        ci = wilson(r["escalated"], r["n"])
        out.append({**r, "rate": r["escalated"] / r["n"], "ci95": ci, "descriptive_only": r["n"] < min_n})
    return out


def _two_prop_p(k1: int, n1: int, k2: int, n2: int) -> float | None:
    if not n1 or not n2:
        return None
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    return math.erfc(abs(k1 / n1 - k2 / n2) / se / math.sqrt(2))


def contested_vs_ex_parte(cases: list[dict], preds: list[dict]) -> dict:
    """Escalation rate of contested endings against ex parte decrees; `flag` is True when contested cases escalate MORE (two-sided p < 0.05)."""
    def count(sel):
        idx = [i for i, c in enumerate(cases) if sel(c.get("ending"))]
        return sum(1 for i in idx if preds[i].get("escalated")), len(idx)

    kc, nc = count(lambda e: e in CONTESTED)
    ke, ne = count(lambda e: e == EX_PARTE)
    if not nc or not ne:
        return {"contested": {"escalated": kc, "n": nc}, "ex_parte": {"escalated": ke, "n": ne}, "flag": False, "note": "one of the two groups is empty"}
    rc, re_ = kc / nc, ke / ne
    p = _two_prop_p(kc, nc, ke, ne)
    return {"contested": {"escalated": kc, "n": nc, "rate": rc, "ci95": wilson(kc, nc)}, "ex_parte": {"escalated": ke, "n": ne, "rate": re_, "ci95": wilson(ke, ne)},
            "difference_contested_minus_ex_parte": rc - re_, "p_two_sided": p, "flag": bool(rc > re_ and p is not None and p < 0.05),
            "direction": "contested escalate MORE" if rc > re_ else "contested escalate less or equally"}


def escalation_report(cases: list[dict], preds: list[dict]) -> dict:
    n_esc = sum(1 for p in preds if p.get("escalated"))
    return {"n": len(cases), "escalated": n_esc, "rate": n_esc / len(cases) if cases else None, "ci95": wilson(n_esc, len(cases)),
            "by": {k: escalation_table(cases, preds, k) for k in ("ending", "verdict", "state", "category")}, "contested_vs_ex_parte": contested_vs_ex_parte(cases, preds)}


def three_views(y: Sequence[bool], pipeline: Sequence[dict], zero_shot: Sequence[dict] | None) -> dict:
    n = len(y)
    pa = [_ans(p) for p in pipeline]
    idx = [i for i, a in enumerate(pa) if a is not None]
    esc = [i for i, a in enumerate(pa) if a is None]
    allm = pm.metrics(list(y), _wrong_if_none(y, pa))
    v1 = {"n": n, "accuracy": allm["accuracy"], "balanced_accuracy": allm["balanced_accuracy"], "mcc": allm["mcc"], "coverage": len(idx) / n if n else None,
          "base_rate_claimant": sum(y) / n if n else None, "basis": "every case; an unanswered case counts as wrong"}
    ya = [y[i] for i in idx]
    am = pm.metrics(ya, [pa[i] for i in idx]) if idx else {}
    base_a = sum(ya) / len(ya) if ya else None
    v2 = {"n_answered": len(idx), "n_total": n, "coverage": len(idx) / n if n else None, "accuracy": am.get("accuracy"), "balanced_accuracy": am.get("balanced_accuracy"),
          "mcc": am.get("mcc"), "accuracy_ci95": pm.bootstrap_ci(ya, [pa[i] for i in idx], "accuracy") if idx else None, "base_rate_claimant_answered": base_a,
          "accuracy_minus_answered_base_rate": (am["accuracy"] - base_a) if am.get("accuracy") is not None and base_a is not None else None,
          "base_rate_claimant_escalated": (sum(y[i] for i in esc) / len(esc)) if esc else None,
          "basis": "answered cases only; read against the answered-case base rate (the escalated cases are a different population)"}
    v3: dict = {"basis": "same answered cases; a zero-shot failure counts as wrong"}
    if zero_shot is not None and idx:
        za = _wrong_if_none(y, [_ans(p) for p in zero_shot])
        pp = [pa[i] for i in idx]
        zz = [za[i] for i in idx]
        mc = pm.paired_mcnemar(ya, pp, zz)
        d = pm.paired_diff_ci([a == t for a, t in zip(pp, ya)], [b == t for b, t in zip(zz, ya)])
        v3.update({"n": len(idx), "pipeline_accuracy": sum(a == t for a, t in zip(pp, ya)) / len(idx), "zero_shot_accuracy": sum(b == t for b, t in zip(zz, ya)) / len(idx),
                   "pipeline_right_zero_shot_wrong": mc["a_right_b_wrong"], "pipeline_wrong_zero_shot_right": mc["a_wrong_b_right"], "mcnemar_p": mc["p"],
                   "accuracy_diff_zero_shot_minus_pipeline": d["diff"], "diff_ci95": [d["lo"], d["hi"]]})
        if esc:
            ye = [y[i] for i in esc]
            v3["zero_shot_on_pipeline_escalated"] = {"n": len(esc), "accuracy": sum(za[i] == y[i] for i in esc) / len(esc), "base_rate_claimant": sum(ye) / len(ye)}
    else:
        v3["note"] = "no zero-shot predictions or no answered cases"
    return {"all_cases_escalated_is_wrong": v1, "answered_only": v2, "vs_zero_shot_same_answered": v3}
