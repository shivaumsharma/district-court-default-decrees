# Paper 1 docket check E-DOCKET-HELDOUT: result (14 Dec 2026 19:05:36 IST (clock read))

Registered in `docs/paper/PREREGISTRATION.md` (entry E-DOCKET-HELDOUT, then the result line). Script `backend/scripts/eci_docket_heldout.py`;
derived rows `backend/data_cache/paper1/eci_docket/heldout.json`, analysis `heldout_analysis.json`, raw responses `raw/` (git-ignored, see `raw/CONDITIONS.md`).
Cross-source evidence, not ground truth (the contested field is court-entered or provider-derived; Paper 2's dev check found it broader than ex parte).

* **Calls:** 1,966 (every answered fully contested H1 and H2 row), all HTTP 200, Rs 2,949 assumed. `rederive` reproduces every derived field from the raw files.
* **Status known:** 1,627 of 1,966 (339 missing or other).
* **Docket says CONTESTED: 94.8% (93.4 to 96.1)**, court-cluster bootstrap, 10,000 replicates. H1 493, H2 1,050 contested rows.
  Debt recovery 94.0% (92.2 to 95.6); other categories 96.9% (95.0 to 98.7). Across 110 courts with at least 5 known rows: 10th percentile 0.83, median 1.00, 90th 1.00.
* **Reading rule (1):** the lower limit (0.934) is above 0.80, so the paper may report cross-source support, with the 339 missing.
* **Secondary:** 84 rows are docket-uncontested; the raw disposal text says ex parte for 17 (16 of them uncontested).
  Our ending vs the docket's disposal: decreed rows 1,316 decree / 44 dismissed / 305 other or missing; dismissed rows 229 dismissed / 11 decree / 61 other or missing.
* **Sensitivity (registered):** on the 1,543 rows the docket calls contested (192 courts), frozen prompt minus case type MCC **-0.015 (-0.045 to +0.015), upper one-sided 95% +0.010**.
  The rule (upper above +0.05, or interval wholly above zero) is not met: **the headline is unchanged.** On all 1,966: -0.009 (-0.035 to +0.017), upper +0.013.

Suggested paper wording (not yet in the paper; needs the author's OK and an equal cut under the length budget):
"Against the court's own docket (eCourtsIndia), 94.8\% (93.4 to 96.1) of the held-out fully contested cases with a recorded status are marked contested (status missing for 339 of 1,966), and on the docket-contested rows the prompt minus case type is $-$0.015 ($-$0.045 to $+$0.015)."
