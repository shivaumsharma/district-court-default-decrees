# Does an LLM Know More Than the Type of Suit? Code, prompts and stored results

Code, prompts, the dated registration log and the aggregate results behind the paper "Does an LLM Know More Than the Type of Suit? Contested Outcomes in Indian District Courts" (Andhra Pradesh and Telangana district civil judgments).

**No judgment text is included.** The judgments come from a community mirror of the public e-Courts archives that has no redistribution licence, so this repository holds no judgment text, no extracts, no LLM-written descriptions, no raw model outputs, no docket records and no party names. It also holds no API keys and no secret key.

## What is here

| Folder | What it holds |
|---|---|
| `backend/scripts/` | Analysis, scoring and prompt-building scripts. The system prompt is in `paper1_second_run.py`; the user prompt and the case-type line are in `paper1_bundle.py`. Case-type baseline, held-out scoring and statistics: `heldout_apts_score.py`, `h2_run_score.py`, `arms_run.py`, `paper_v3_analyses.py`, `paper_round3_macros.py`. Large open-model check: `frontier_check.py` (registered runner, unchanged since registration) and `frontier_heldout.py`. Hint-only and party-swap tests: `hint_swap_run.py` (R20). Docket check: `eci_docket_pilot.py`, `eci_docket_heldout.py`, `eci_docket_aud1.py`. Figures: `paper_main_figure.py` (Figure 1) and `paper_nondebt_figure.py` (Figure 2). Tables written from the stored results: `paper_v3_macros.py`, `paper_v3_auroc.py`, `paper_v3_auroc2.py` and `paper_v3_tables2.py` (they need the case-level data package). LoRA fine-tuning: `llm_lora_oof.py`. |
| `backend/app/` | Library modules the scripts import (language-model clients, text extraction). |
| `audits/` | Scripts behind the audit of earlier Indian benchmarks (`prior_work/`) and the selection and leakage checks (`own/`). |
| `registration/PREREGISTRATION.md` | The dated registration log: what was fixed before each result, and what was not. `registration/INDEX.md` lists the entries the paper relies on. |
| `paper/generated/` | The tables (`tables/`), figures (`figures/`) and number macros the paper is built from. |
| `research/paper/frontier_check/` | The large open-weight check: model settings (`models.yaml`, which holds no keys), the only difference between the two prompt conditions (`conditions_diff.txt`) and the plan written before any held-out row was used (`FREEZE.md`). |
| `tools/` | `pin_from_my_machine.py`, which writes `requirements.txt` from the installed package versions. |
| `results/` | Aggregate result reports written by the scripts (counts, statistics and intervals; no case identifiers), and `results/json/` with the aggregate inputs of the figures. |

## Rebuilding

Install the packages in `requirements.txt` (Python 3.11 or later), then run from the repository root:

```
sh paper/reproduce.sh
```

It needs no model, no network and no case data. It does three things:

* **Figure 2** (`backend/scripts/paper_nondebt_figure.py`) is rebuilt from `results/PAPER_V3_ANALYSES.md`, `results/json/s1_analysis.json` and `results/json/r20_analysis.json`.
* **Figure 1** (`backend/scripts/paper_main_figure.py --springer`) is rebuilt from `paper/generated/tables/tab_headline_short.tex` (panel a) and `results/json/design_2x2.json` (panel b).
* **The headline numbers** quoted in the paper are checked against the stored reports in `results/`.

Each script can also be run on its own from `backend/`: `python -X utf8 -m scripts.<name>`. Each script's docstring says what it reads and writes.

**The tables and the statistics** are computed from case-level predictions and labels, which are not in this repository. They will be released as a separate package keyed by HMAC-SHA256 hashes of the case identifiers. Until then, the reports in `results/` give every number the paper uses.

**The registration log** is `registration/PREREGISTRATION.md`; `registration/INDEX.md` lists the entries the paper relies on.

## Models

| Role in the paper | Model identifier | Where it is set |
|---|---|---|
| Frozen prompt (hosted) | `sarvam-105b`, temperature 0 | `backend/scripts/paper1_second_run.py`, `backend/scripts/eval_models.py` |
| Open models on development | `llama3.1:8b`, `qwen2.5:14b` (served locally with Ollama) | `backend/scripts/e3_eval.py` (client: `backend/app/llm/providers/ollama.py`) |
| Fine-tuned LLM (LoRA, three seeds) | `Qwen2.5-1.5B-Instruct` | Training: `backend/scripts/llm_lora_oof.py`; results read by `backend/scripts/r19_analysis.py` |
| Supervised text baseline | `law-ai/InLegalBERT` | `backend/scripts/paper1_supervised.py` |
| Large open-weight check | `nvidia/nemotron-3-ultra-550b-a55b` on NVIDIA's hosted API (`integrate.api.nvidia.com`), temperature 0, at most 2,000 output tokens | `research/paper/frontier_check/models.yaml`, read by `backend/scripts/frontier_check.py`; the plan registered before the run is `research/paper/frontier_check/FREEZE.md` |
| Closed model check (Gemini 4 Carbon) | `google/gemini-4-carbon` through OpenRouter (Google AI Studio flex tier), reasoning effort medium, at most 8,000 output tokens, condition A, a fixed random half (983 rows) of the held-out set | `research/paper/openrouter_check/models.yaml`, read by `backend/scripts/openrouter_check.py`; the half is drawn by `backend/scripts/openrouter_half.py` (the list of case identifiers is not included; its SHA-256 is in the registration log) |

## Notes

* **The frontier-check plan.** `research/paper/frontier_check/FREEZE.md` was drafted with an AI assistant at my instruction. I reviewed and approved it on 10 Dec 2026 at 14:11 IST, before it was frozen and registered on OSF at 14:31 IST. The file is kept exactly as registered, including its own note on who took each decision. The four registered files (`FREEZE.md`, `models.yaml` and `conditions_diff.txt` in that folder, and `backend/scripts/frontier_check.py`) are unchanged since registration. The OSF record lists their SHA-256 hashes: `FREEZE.md` and `conditions_diff.txt` match as they are; `models.yaml` and `frontier_check.py` match once their line endings are converted to Windows (CRLF), the form in which they were uploaded.
* The salts that assigned case identifiers to the development and test splits are withheld: the split scripts read `PROJ_SPLIT_SALT` from the environment, so they run but do not reproduce the published splits. The released split assignments will come with the data package. The secret key for the released identifier hashes is not included either.
* In this copy, one case number (docket pilot script and registration log), the split salts quoted in the registration log, and example judge names in code comments were replaced with placeholders. Nothing else in the registration log was changed.
* Paths such as `data_cache/` point to local data that is not released.
* Case identifiers and party names that appeared in code comments as examples were replaced with placeholders or made-up names.

Assisted by Claude.

## Licence

MIT (see `LICENSE`). The licence covers the code and the files in this repository only; it grants no rights to the court judgments, which are not included.
