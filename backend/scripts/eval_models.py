"""Pin ONE pipeline model and ONE judge model for evaluation runs, and record their exact IDs in every output.

Why: the provider routes each task to a "fast" model (classification, retrieval) or a "reasoning" model (analysis, mediation, drafting), and the judge call used the
fast one while the paper draft said `sarvam-105b`. A result that cannot say which model produced it is not a result. Import and call `pin()` BEFORE importing anything
from `app` (the LLM config is read once, at import):

    from scripts import eval_models
    eval_models.pin()
    from app import llm

`stamp()` returns the dict to write into every output file: model IDs, provider, engine switch, date. Changing the pins is a deliberate act (environment variables
DIGINYAYA_EVAL_PIPELINE_MODEL / DIGINYAYA_EVAL_JUDGE_MODEL) and shows up in the stamp, in the real-winner cache key, and in the pre-registration manifest.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

DEFAULT_PIPELINE_MODEL = "sarvam-105b"
DEFAULT_JUDGE_MODEL = "sarvam-105b"


def pipeline_model() -> str:
    return os.environ.get("DIGINYAYA_EVAL_PIPELINE_MODEL", DEFAULT_PIPELINE_MODEL)


def judge_model() -> str:
    return os.environ.get("DIGINYAYA_EVAL_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)


def pin(use_llm: bool = True) -> dict:
    """Force every provider task onto the pinned pipeline model. Must run before `app.llm` is imported. Returns the stamp."""
    m = pipeline_model()
    os.environ["SARVAM_FAST_MODEL"] = m
    os.environ["SARVAM_REASONING_MODEL"] = m
    os.environ.setdefault("DIGINYAYA_LLM_PROVIDER", "sarvam")
    os.environ["DIGINYAYA_USE_LLM"] = "1" if use_llm else "0"
    return stamp()


def stamp() -> dict:
    return {
        "pipeline_model": pipeline_model(), "judge_model": judge_model(),
        "provider": os.environ.get("DIGINYAYA_LLM_PROVIDER", "auto"),
        "engine": "llm" if os.environ.get("DIGINYAYA_USE_LLM", "1") != "0" else "scripted",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }


# Price list used to log the ACTUAL cost of a run (rupees per 1,000,000 tokens, excluding GST). Source: the project owner, 10 Nov 2026 ("sarvam-105b Rs 15 per 1M input, Rs 60 per 1M
# output, excl. GST"). Not read from any Sarvam page by this code; re-check against the invoice. A model not listed here has no cost logged rather than a guessed one.
PRICE_INR_PER_M = {"sarvam-105b": {"input": 15.0, "output": 60.0}}


def cost_inr(prompt_tokens: int, completion_tokens: int, model: str | None = None) -> float | None:
    """Rupees, excluding GST, from token counts. None when the model's price is not on file."""
    p = PRICE_INR_PER_M.get(model or pipeline_model())
    if p is None:
        return None
    return prompt_tokens / 1e6 * p["input"] + completion_tokens / 1e6 * p["output"]
