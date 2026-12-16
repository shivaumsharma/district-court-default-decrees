# Does an LLM Know More Than the Type of Suit? Code, prompts and stored results

Code, prompts, the dated registration log and the aggregate results behind the paper "Does an LLM Know More Than the Type of Suit? Contested Outcomes in Indian District Courts" (Andhra Pradesh and Telangana district civil judgments).

**No judgment text is included.** The judgments come from a community mirror of the public e-Courts archives that has no redistribution licence, so this repository holds no judgment text, no extracts, no LLM-written descriptions, no raw model outputs, no docket records and no party names. It also holds no API keys and no secret key.

## What is here

| Folder | What it holds |
|---|---|
| `backend/scripts/` | Analysis, scoring and prompt-building scripts. The system prompt is in `paper1_second_run.py`; the user prompt and the case-type line are in `paper1_bundle.py`. Case-type baseline, held-out scoring and statistics: `heldout_apts_score.py`, `h2_run_score.py`, `arms_run.py`, `paper_v3_analyses.py`, `paper_round3_macros.py`. Large open-model check: `frontier_check.py` (registered runner, unchanged since registration) and `frontier_heldout.py`. Hint-only and party-swap tests: `hint_swap_run.py` (R20). Docket check: `eci_docket_pilot.py`, `eci_docket_heldout.py`, `eci_docket_aud1.py`. Figures: `paper_main_figure.py` (Figure 1) and `paper_nondebt_figure.py` (Figure 2). |
| `backend/app/` | Library modules the scripts import (language-model clients, text extraction). |
| `audits/` | Scripts behind the audit of earlier Indian benchmarks (`prior_work/`) and the selection and leakage checks (`own/`). |
| `registration/PREREGISTRATION.md` | The dated registration log: what was fixed before each result, and what was not. |
| `paper/generated/` | The tables (`tables/`), figures (`figures/`) and number macros the paper is built from. |
| `results/` | Aggregate result reports written by the scripts (counts, statistics and intervals; no case identifiers), and `results/json/` with the aggregate inputs of the figures. |

## Rebuilding

The scripts run from `backend/` with Python 3.11 or later: `python -X utf8 -m scripts.<name>`. Each script's docstring says what it reads and writes.

* **Figure 2** (`paper_nondebt_figure.py`) reads only aggregate files: `results/PAPER_V3_ANALYSES.md`, `results/json/s1_analysis.json` and `results/json/r20_analysis.json`. To run it from this repository, point its `V3` and `P1` paths at those files.
* **Figure 1, panel (a)** reads the headline table (`paper/generated/` and the paper's table source); **panel (b)** reads `results/json/design_2x2.json`.
* **The tables and the statistics** are computed from case-level predictions and labels, which are not in this repository. They will be released as a separate package keyed by HMAC-SHA256 hashes of the case identifiers. Until then, the reports in `results/` give every number the paper uses.

## Notes

* The salts that assigned case identifiers to the development and test splits are withheld: the split scripts read `PROJ_SPLIT_SALT` from the environment, so they run but do not reproduce the published splits. The released split assignments will come with the data package. The secret key for the released identifier hashes is not included either.
* In this copy, one case number (docket pilot script and registration log), the split salts quoted in the registration log, and example judge names in code comments were replaced with placeholders. Nothing else in the registration log was changed.
* Paths such as `data_cache/` point to local data that is not released.

## Licence

MIT (see `LICENSE`). The licence covers the code and the files in this repository only; it grants no rights to the court judgments, which are not included.
