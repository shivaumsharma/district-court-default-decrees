# Index to the registration log

`PREREGISTRATION.md` is the full dated log (one file of about 410 KB). This page lists only the entries the paper's claims rest on, in the order they happened. Line numbers refer to `PREREGISTRATION.md`. Times are India Standard Time and are the times written in the log.

The times are the author's own record. The commits the entries cite, and the split tag `district-split-v1`, are in the author's private repository; the frontier-check plan also has its OSF registration date (10 Dec 2026 14:31 IST). See line 459 (a).

## How to read it

* An entry that says "registered BEFORE" was written before the run it describes. A "result" entry was written after the run.
* The registered test split (`district-split-v1`, frozen 11 Nov 2026 14:34 IST, line 10) was not used for any result in the paper.
* The confirmatory claims are the H1 and H2 comparisons of the frozen prompt against case type. Everything else is exploratory or a check; the paper's Section 4.3 gives the status of each claim.

## Entries the paper relies on

| What | Plan written (line) | Result (line) | Report in `results/` |
|---|---|---|---|
| Split freeze | 11 Nov 2026 14:34 IST (line 10) | n/a | n/a |
| H1, first held-out set | 26 Nov 2026 13:51 IST (line 291); amendments 14:36 IST (line 293); case-type baseline 14:42 IST (line 295) | 26 Nov 2026 17:40 IST (line 301) | `H1_HELDOUT_APTS.md` |
| R12, revision analyses | 27 Nov 2026 02:20 IST (line 305) | in later entries | `PAPER_V3_ANALYSES.md` |
| R13 and R14, four-shot prompt | 27 Nov 2026 03:05 IST (line 307) | 27 Nov 2026 (line 309) | `PAPER_V3_ANALYSES.md` |
| R15, non-debt AUROC check | 27 Nov 2026 (line 311) | 27 Nov 2026 (line 312) | `PAPER_V3_ANALYSES.md` |
| R16, stronger non-debt baseline | 27 Nov 2026 (line 314) | in later entries | `PAPER_V3_ANALYSES.md` |
| H2, second held-out set | 27 Nov 2026 (line 316) | 27 Nov 2026 (lines 320, 322, 324) | `H2_ANALYSIS.md` |
| TF-IDF ranking on H2 (not registered) | none | 27 Nov 2026 (line 326) | `H2_EXTRA.md` |
| R17, extra seeds and the LoRA fine-tuned LLM | 27 Nov 2026 (line 318) | 27 Nov 2026 (line 328) | `R17_ANALYSIS.md` |
| S1, party swap on non-debt rows | 30 Nov 2026 23:45 IST (line 342) | 1 Dec 2026 00:05 IST (line 344) | `S1_RESULT.md` |
| T1, threshold-matched comparison | 1 Dec 2026 (line 346) | 1 Dec 2026 (line 348) | `T1_RESULT.md` |
| R18, prompt without the case-type line | 1 Dec 2026 21:50 IST (line 352); time correction (line 357) | 1 Dec 2026 23:50 IST (line 362) | `R18_RESULT.md` |
| R19, two more LoRA seeds | 1 Dec 2026 21:52 IST (line 353); stopped and restarted (lines 363, 364) | 3 Dec 2026 03:49 IST (line 366) | `R19_RESULT.md` |
| R20, hint-only and no-hint party swap | 10 Dec 2026 11:52 IST (line 367) | 10 Dec 2026 13:34 IST, recorded in the log at line 459 (b) | `R20_RESULT.md` |
| Large open-weight model (Nemotron 3 Ultra) | 10 Dec 2026: the plan is `research/paper/frontier_check/FREEZE.md` v1, registered on OSF (the log mentions it at line 369) | 11 Dec 2026 00:56 IST, recorded in the log at line 459 (c) | `FRONTIER_RESULT.md` |
| Closed model, Gemini 4 Carbon (E-OPENROUTER-HELDOUT) | 18 Dec 2026 14:20 IST (line 447) | 18 Dec 2026 16:00 IST (lines 449 to 453) | `OPENROUTER_RESULT.md` |
| Docket check of the held-out labels | 14 Dec 2026 18:15 IST (line 383) | 14 Dec 2026 19:05 IST (line 385) | `DOCKET_RESULT.md` |

## Spots in the log that were left open

Each was closed on 19 Dec 2026 by one dated entry at line 459; the old lines were not edited.

1. **Line 3, status "DRAFT-HC":** the final tag `prereg-v1` was never created (line 459 (d)).
2. **Lines 127 and 183, endpoint on the participation group:** never decided and moot, because it applied to the registered test split, which was never scored; nothing changed (line 459 (e)).
3. **Line 176, test ex parte sample:** never drawn (line 459 (f)).
4. **Line 182, dismissed-for-default rule:** the hand check was never done; those cases are excluded from every result (line 459 (g)).
5. **Line 199, respondent-appearance extractor:** corrected: it reads the judgment text before the first decision marker, not the case signals (line 459 (h)).

## Files the log mentions that are not in this repository

The log refers to commits (for example `eb366d2`, `162aa03`, `236a5c5`, `269d2fd`), the git tag `district-split-v1`, files under `docs/paper/` and `backend/data_cache/`, and about 60 scripts that are not part of this public copy. The result reports it names under `docs/paper/` are in `results/` here.
