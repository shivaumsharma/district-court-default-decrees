# Paper 1 hearing history vs case type on the held-out rows (exploratory; entry E-STAGE-HELDOUT)

held-out rows 1966; with a docket record and decision date 1627. Rows with an EX-PARTE hearing purpose: 44 (reported, not removed). Design: Paper 2's registered stage analysis, unchanged, on the answered fully contested H1+H2 rows; 5 court-grouped folds; baseline = case-type LR trained on the training folds.

| stage | n | claimant rate | model | MCC (95% CI) | case type on the same rows | difference (paired 95% CI) | AUROC (95% CI) | AUROC case type |
|---|---|---|---|---|---|---|---|---|
| filing | 1627 | 85.0% | LR | +0.379 (+0.318 to +0.433) | +0.377 | +0.002 (-0.006 to +0.008) | 0.776 (0.736 to 0.812) | 0.732 |
| filing | 1627 | 85.0% | HGB | +0.371 (+0.316 to +0.424) | +0.377 | -0.006 (-0.035 to +0.024) | 0.750 (0.704 to 0.791) | 0.732 |
| first hearing | 1617 | 85.0% | LR | +0.374 (+0.316 to +0.426) | +0.380 | -0.006 (-0.026 to +0.010) | 0.769 (0.725 to 0.806) | 0.732 |
| first hearing | 1617 | 85.0% | HGB | +0.259 (+0.194 to +0.322) | +0.380 | -0.121 (-0.174 to -0.073) | 0.707 (0.659 to 0.747) | 0.732 |
| written statement | 1097 | 88.3% | LR | +0.375 (+0.289 to +0.451) | +0.384 | -0.009 (-0.047 to +0.031) | 0.798 (0.749 to 0.843) | 0.710 |
| written statement | 1097 | 88.3% | HGB | +0.238 (+0.158 to +0.308) | +0.384 | -0.146 (-0.213 to -0.087) | 0.720 (0.658 to 0.770) | 0.710 |
| issues framed | 947 | 86.3% | LR | +0.369 (+0.284 to +0.446) | +0.348 | +0.021 (-0.022 to +0.069) | 0.787 (0.735 to 0.835) | 0.699 |
| issues framed | 947 | 86.3% | HGB | +0.236 (+0.149 to +0.316) | +0.348 | -0.113 (-0.194 to -0.031) | 0.713 (0.663 to 0.760) | 0.699 |
| plaintiff evidence | 1351 | 84.9% | LR | +0.364 (+0.304 to +0.423) | +0.378 | -0.014 (-0.031 to +0.003) | 0.769 (0.728 to 0.809) | 0.719 |
| plaintiff evidence | 1351 | 84.9% | HGB | +0.209 (+0.149 to +0.270) | +0.378 | -0.169 (-0.228 to -0.107) | 0.714 (0.669 to 0.761) | 0.719 |
| defendant evidence | 1107 | 85.5% | LR | +0.355 (+0.282 to +0.420) | +0.372 | -0.017 (-0.047 to +0.011) | 0.785 (0.741 to 0.826) | 0.722 |
| defendant evidence | 1107 | 85.5% | HGB | +0.178 (+0.103 to +0.258) | +0.372 | -0.194 (-0.281 to -0.107) | 0.727 (0.672 to 0.777) | 0.722 |
| arguments | 1268 | 82.3% | LR | +0.362 (+0.301 to +0.418) | +0.365 | -0.003 (-0.017 to +0.011) | 0.749 (0.703 to 0.789) | 0.715 |
| arguments | 1268 | 82.3% | HGB | +0.206 (+0.142 to +0.274) | +0.365 | -0.159 (-0.217 to -0.097) | 0.725 (0.689 to 0.760) | 0.715 |

Reading: one table, no tuning, no stage dropped. Exploratory: the held-out rows were scored before; not a confirmatory test.
