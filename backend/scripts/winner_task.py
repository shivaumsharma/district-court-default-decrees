"""Winner-task definition (Paper 1). FINAL scope decision, 11 Nov 2026.

  contested         decreed, dismissed            PRIMARY set (tag-based, pending validation).
  default           ex_parte_decreed              In the winner task, its own stratum, always reported separately, never pooled into the primary endpoint. Winner = claimant by the tag rule.
  dismissed_default dismissed_default             ON HOLD (decision pending a hand check of 15 cases, requested 11 Nov 2026: the cached LLM reading says claimant for 37 of 140). The scoring is NOT changed: no tag rule is
                                                  applied to it (the run's TAG_WINNER does not contain it and neither does this module), and because no winner label may come from an LLM reading, these cases are held OUT of the winner-task
                                                  view for now and counted separately. After the hand check set DISMISSED_DEFAULT_RULE = "respondent_by_tag" (the tag rule: respondent wins, own stratum outside the primary set) or leave "held".
  EXCLUDED from the winner task (no adjudicated or determinable winner), counted and reported separately:
                    compromise, withdrawn         the parties settled or the claimant withdrew.
                    unknown                       ending not determinable by the rules.
  NO WINNER LABEL EVER COMES FROM AN LLM READING. A real winner is one of: a human label, the court's disposal field (High Court), or the ending-tag rule (decreed and ex_parte_decreed: claimant;
  dismissed: respondent; dismissed_default: respondent ONLY if DISMISSED_DEFAULT_RULE is switched on after the hand check). A case whose label in the run came from an LLM reading of the outcome text (y_source "cache" or "llm") is excluded at analysis time and counted, unless its
  tag fixes the winner, in which case the tag rule replaces the LLM label (that is how dismissed_default cases get their label). Predictions are never re-run: this is a filter and a relabel at analysis time.
Every count is reported beside the results; none is dropped silently.
"""
from __future__ import annotations

import collections

CONTESTED = frozenset({"decreed", "dismissed"})
DEFAULT = frozenset({"ex_parte_decreed"})
DISMISSED_DEFAULT = frozenset({"dismissed_default"})
NO_WINNER = frozenset({"compromise", "withdrawn", "unknown"})
DISMISSED_DEFAULT_RULE = "held"          # "held" (current: hold out of the winner task, scoring unchanged) | "respondent_by_tag" (apply the tag rule after the hand check)
TAG_WINNER = {"ex_parte_decreed": True, "decreed": True, "dismissed": False}      # the ending-tag rule, identical to judge_real_outcomes.TAG_WINNER; dismissed_default added only via the switch above
NON_LLM_SOURCES = frozenset({"ending_tag", "label", "metadata_disposal", "ending_tag_dismissed_default"})
LLM_SOURCES = frozenset({"cache", "llm"})

POLICY = {"contested": sorted(CONTESTED), "default": sorted(DEFAULT), "dismissed_default_kept_respondent_wins": sorted(DISMISSED_DEFAULT), "excluded": sorted(NO_WINNER)}


def tag_winner_map() -> dict:
    return {**TAG_WINNER, **({"dismissed_default": False} if DISMISSED_DEFAULT_RULE == "respondent_by_tag" else {})}


def stratum(ending: str | None) -> str:
    if ending in CONTESTED:
        return "contested"
    if ending in DEFAULT:
        return "default"
    if ending in DISMISSED_DEFAULT:
        return "dismissed_default"
    if ending in NO_WINNER:
        return "excluded"
    return "untagged"


def resolve(case: dict) -> tuple[bool | None, str]:
    """(winner or None, reason). None = excluded; the reason names why, or the label source that was kept."""
    e = case.get("ending")
    if e in NO_WINNER:
        return None, f"excluded_{e}"
    if e in DISMISSED_DEFAULT and DISMISSED_DEFAULT_RULE == "held":
        return None, "held_dismissed_default"
    src = case.get("y_source")
    tw = tag_winner_map()
    if e in tw and (src in LLM_SOURCES or src is None or e in DISMISSED_DEFAULT):
        return tw[e], "ending_tag_dismissed_default" if e in DISMISSED_DEFAULT else "ending_tag"
    if src in LLM_SOURCES:
        return None, "excluded_llm_label"
    if src in NON_LLM_SOURCES or src is None:
        return case.get("y"), str(src or "label")
    return None, "excluded_unknown_label_source"


def counts(cases: list[dict]) -> dict:
    """Counts by ending tag, by stratum and by exclusion reason, over a list of cases (each with `ending`, `y_source`)."""
    by_end = collections.Counter(str(c.get("ending")) for c in cases)
    reasons = collections.Counter(resolve(c)[1] for c in cases)
    return {"n": len(cases), "by_ending": dict(by_end), "by_stratum": dict(collections.Counter(stratum(c.get("ending")) for c in cases)), "reasons": dict(reasons),
            "held_dismissed_default": reasons.get("held_dismissed_default", 0), "excluded": sum(v for k, v in reasons.items() if k.startswith("excluded") or k.startswith("held")), "excluded_by_ending": {e: by_end.get(e, 0) for e in sorted(NO_WINNER)},
            "excluded_llm_label": reasons.get("excluded_llm_label", 0), "dismissed_default_relabelled": sum(1 for c in cases if c.get("ending") in DISMISSED_DEFAULT and c.get("y") is not False and DISMISSED_DEFAULT_RULE != "held")}


def in_winner_task(case: dict) -> bool:
    return resolve(case)[0] is not None


def apply(data: dict) -> dict:
    """The winner-task view of a predictions document: cases with no determinable winner are dropped (predictions in step) and y is replaced by the tag rule where the tag fixes the winner."""
    keep, cases = [], []
    for i, c in enumerate(data["cases"]):
        w, reason = resolve(c)
        if w is None:
            continue
        keep.append(i)
        cases.append({**c, "y": w, "y_source": reason if reason == "ending_tag_dismissed_default" else c.get("y_source")})
    return {**data, "cases": cases, "predictions": {k: [v[i] for i in keep] for k, v in data["predictions"].items()}}
