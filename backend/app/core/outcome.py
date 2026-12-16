"""Who prevailed, as a structured fact computed in code from the relief the pipeline decided.

Why this exists: the evaluation used to ask an LLM judge to read the AI's drafted order and say whether the claimant won. On identical
AI outputs that judge was not repeatable (measured 10 Nov 2026 on 192 High Court dev cases: the AI-winner boolean changed in 16.1% of three identical runs, 95% CI 11.6 to 22.0;
docs/paper/results/flip_rate.md), so the headline metric moved with judge noise. The pipeline already
decides a relief type and an amount; the winner follows from those, so it is recorded here, deterministically, next to the order.

Rule (one place, tested):
  * "dismissed"                                    -> respondent prevails (claimant_prevailed = False)
  * monetary relief (full_refund, partial_refund,
    compensation)                                  -> claimant prevails only if the awarded amount is > 0
  * non-monetary relief the court would order
    (injunction, declaration, heirship_declaration,
    replacement, possession, partition,
    specific_performance, reinstatement)                          -> claimant prevails (an incidental amount does not change that)
  * arbitration_referral                           -> no winner (None): the matter is sent elsewhere, nothing is decided
  * any other / missing type                       -> None (unknown), never guessed

None is excluded from winner accuracy and counted separately, so it can never silently count as a correct or wrong call.
"""
from __future__ import annotations

MONETARY_TYPES = frozenset({"full_refund", "partial_refund", "compensation"})
NON_MONETARY_TYPES = frozenset({
    "injunction", "declaration", "heirship_declaration", "replacement", "possession", "partition", "specific_performance",
    "reinstatement",
})
NO_WINNER_TYPES = frozenset({"arbitration_referral"})
OUTCOME_RULE_VERSION = "1"


def claimant_prevailed(relief_type: str | None, amount: float | int | None) -> bool | None:
    """True/False when the relief decides a winner; None when it does not (referral, unknown type)."""
    if relief_type == "dismissed":
        return False
    if relief_type in MONETARY_TYPES:
        try:
            return float(amount or 0) > 0
        except (TypeError, ValueError):
            return None
    if relief_type in NON_MONETARY_TYPES:
        return True
    return None  # arbitration_referral, empty, or a type this rule has not been told about
