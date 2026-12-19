# Frontier check for Paper 1: pre-registration (v1, approved by the author 10 Dec 2026, to be posted on OSF before any held-out row is used)

**Status.** Written 10 Dec 2026 by the assistant under the author's instruction to take the needed decisions; every decision below was taken by the assistant and is marked **[decided]**. The author read and approved this file on 10 Dec 2026. It becomes frozen when posted on OSF; the author then replies "go" in chat, and only after both is any held-out row read, sent to any model or scored. Nothing in this file has been run on a held-out row.

## 1. Purpose and hypothesis

A reviewer's objection to Paper 1: the headline "no model beats case type" rests on one hosted model (sarvam-105b), whose prompt contains a case-type line plus a reference claimant rate. Removing that line drops its MCC by 0.21, so the null may reflect that model and that prompt rather than LLMs in general.

* **H-F1.** On the 1,966 held-out fully contested rows (H1 629 + H2 1,337), a large hosted model given the frozen prompt (condition A) does not score higher MCC than the case-type baseline.
* **H-F2.** The same model given the prompt without the case-type block (condition B) scores lower MCC than in condition A (the case-type line carries part of the signal).

Both are reported as measured, whatever they show. A model "beats case type" only if the lower 95% limit of (model MCC minus baseline MCC) is above 0; otherwise the paper says it does not beat it, and does not claim equivalence.

## 2. Conditions

* **A** = the frozen prompt exactly as built by `backend/scripts/paper1_bundle.py::bundle_prompt` with system prompt `backend/scripts/paper1_second_run.py::system_prompt(True)`.
* **B** = A with the block from `type_line` (CASE TYPE line plus REFERENCE rate line) removed, as `backend/scripts/arms_run.py::no_line_prompt` does.
* The diff is in `conditions_diff.txt` (same folder). The system prompt, extract, claim amount and JSON request are identical in A and B. The prompt text is not edited in any other way.
* **Condition A on held-out rows [decided]:** the case-type block uses the same recipe as the frozen Sarvam held-out run (`backend/scripts/heldout_apts_score.py::cmd_chh2`): predicted category from the new extract (`predicted_categories`) and the dev-only prior (`prior_for(cat, dev_priors())`). Nothing is recomputed from held-out outcomes.

## 3. Models

**Selection rule (feasibility only) [decided].** From the 20-row development pilot (`conditions A and B`, 40 calls per model; no MCC or accuracy computed), a model is eligible if all hold: (i) strict parse failure at most 10%; (ii) finish reason "stop" on at least 90% of calls (not cut off at the 2,000-token cap); (iii) the returned model id equals the requested id on every call; (iv) the projected time to finish all 3,932 calls on one account at its stated limits and observed latency is at most 7 days. Among eligible models, at most two are run, preferring different labs and, within that, the larger model. A model that fails the rule is reported as "not run: infeasible" with its pilot numbers. No model is chosen or dropped on how it scores. If a model drops out of the provider's catalogue during the run, it is stopped, logged and reported as incomplete; no other model fills its rows.

**Pilot candidates (open-weight, free tiers, all keys in `backend/.env`):** `openai/gpt-oss-120b` (Groq), `nvidia/nemotron-3-ultra-550b-a55b` (NVIDIA), `moonshotai/kimi-k3.1-pro` (NVIDIA).

**Models to be run:** `openai/gpt-oss-120b` (Groq free tier) and `nvidia/nemotron-3-ultra-550b-a55b` (NVIDIA build trial API). `moonshotai/kimi-k3.1-pro` is **not run: infeasible** under the rule (strict parse failure 40% against a 10% limit; 16 of 40 calls hit the 2,000-token cap; median latency 128 s). The rule was written before the pilot table was read; the table only applied it.

**No closed frontier model is included in this registration.** A closed model (for example through a paid tier) would need a separate, dated amendment posted before its first held-out call. The paper must say the models run here are open-weight and that closed frontier systems were not tested.

## 4. Settings (all models) [decided]

Temperature 0. Maximum 2,000 output tokens (the cap used for the Sarvam arms). JSON mode requested (`response_format` json_object) where the provider accepts it; the row records whether it was used. One call per (model, condition, row); transport retries (HTTP 429, 5xx, network errors) with exponential backoff, no retry on a wrong or unparseable answer (the Sarvam arms allowed up to three attempts; at temperature 0 this is a minor difference and is stated in the paper). One account per provider; limits respected by a limiter; no key rotation. The provider, the requested model id and the returned model id are stored with every row, with the raw response, token counts, latency and timestamp (`backend/scripts/frontier_check.py`, cache `backend/data_cache/paper1/frontier/cache.jsonl`). Every call is cached before the next is made, so an interrupted run resumes without repeating calls.

## 5. Rows, metric and analysis [decided]

* **Rows:** the 1,966 held-out fully contested rows, the same set and order as `arms_run.build_cases('z_ho')`. Every model is scored on the same rows; a guard (`row_set_guard.assert_same_rows`) stops the analysis if any model's rows differ.
* **Primary metric:** MCC of the model's boolean answer `claimant_prevails` against the held-out label, with no threshold tuning (a probability threshold would need a development run per model and condition, which is not done).
* **Baseline:** the paper's case-type baseline, fitted on development data only (`heldout_apts_score.dev_fits`).
* **Intervals:** court-cluster paired bootstrap, 10,000 replicates, seed 11, 95% percentile intervals, the same procedure as the other held-out analyses in the paper (the author's draft instruction named 1,000 replicates; 10,000 is used to match the paper and costs nothing).
* **Primary comparisons:** (1) each model in condition A against the case-type baseline; (2) A against B within each model.
* **Agreement statistic:** for each model and condition, the share of rows on which its boolean answer equals the case-type baseline's boolean prediction.
* **Parse failures:** a row with no valid answer (the boolean and a probability in [0, 1], accepted by the same rule as `arms_run.py`) counts as a wrong prediction (the opposite of the label) in the primary analysis; the analysis is repeated excluding those rows, and the number of failures per model and condition is reported.
* **Reported:** MCC with interval for each model and condition, the baseline MCC, the differences, parse-failure counts, the agreement share, and a per-row predictions file. Anything not listed here goes under a separate heading "Exploratory (not pre-registered)".

## 6. Data handling (to be confirmed by the author before posting)

Prompts contain text extracted from district-court judgments that carry no redistribution licence. The pilot already sent 20 development rows (both conditions) to each of the providers below; the run would send the 1,966 held-out extracts (both conditions) to each model that is run.

* **Groq (free tier).** Its documentation describes data controls with an opt-in Zero Data Retention setting. Sources disagree on default retention (one page says no retention by default, another mentions 30 days for abuse and reliability checks) and I could not confirm a training statement on Groq's own pages. Not yet verified for this account.
* **NVIDIA (build.nvidia.com trial API).** I could not retrieve the trial terms. A staff reply on the developer forum says content is used to provide the service; retention after the session and training use are not clear. NVIDIA may monitor content sent through the API. Not yet verified.
* The paper's third-party-processing paragraph (Ethics) already states that earlier runs used a commercial API and free tiers whose settings were not verified. If the author confirms settings before the run (for example Groq Zero Data Retention switched on), this paragraph must record them with the date; if not, it must say that provider settings were not verified and that prompts may have been retained or used by the providers.

## 7. Conflicts of interest and limits

The earlier headline model comes from a program the author participates in (declared in the submission form and in the named version of the paper). The models here are from unrelated labs. They are open-weight; no closed frontier model is tested, and the paper says so. The held-out rows were already scored once with the Sarvam prompt; this check re-uses them for new models and conditions under this registration, and the earlier registered result is unchanged. Two further Sarvam tests on the same rows (R20: a hint-only prompt and a party swap without the case-type line) were run on 10 Dec 2026 under their own registration entry before this file was posted; they are not part of this registration.

## 8. Pilot record (development rows only, no accuracy computed)

Development pilot, 20 rows x 2 conditions = 40 calls per model, run 10 Dec 2026. Feasibility only: no MCC, accuracy or agreement was computed on these rows.

| model | provider | in tok/call | out tok/call | strict parse fail | finish != stop | returned id differs | median latency (s) | limit | projected time for 3,932 calls |
|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | Groq | 1776 | 403 | 0% | 0/40 | 0 | 1.7 | 30 rpm, 1,000 rpd, 8,000 tpm | about 3.9 days (daily cap binds) |
| nvidia/nemotron-3-ultra-550b-a55b | NVIDIA | 1840 | 958 | 0% | 0/40 | 0 | 22.5 | 40 rpm (unverified) | about 1 day sequential (3,932 x 22.5 s), less with a few parallel calls |
| moonshotai/kimi-k3.1-pro | NVIDIA | 1832 | 1460 | 40% | 16/40 | 0 | 127.9 | 40 rpm (unverified) | not eligible (parse and cap failures); about 5.8 days sequential |

Rate limits are the figures seen in provider responses or documentation and may differ for this account. Rule outcome: Groq gpt-oss-120b eligible; NVIDIA Nemotron eligible; Kimi ineligible.
