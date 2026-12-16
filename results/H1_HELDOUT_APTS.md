# H1: held-out AP/Telangana replication set (H1 held-out AP Telangana); scored once; every model fit on dev only

Rows: contested 1,499; fully contested 675; fully contested with a parsed C+H2 answer 629. Fixed C+H2 threshold from dev: 0.75 (dev fully contested rows 1,861, dev MCC at that threshold +0.284).

**Primary (C+H2 minus canonical case type, contested MCC, fully contested rows, court-cluster bootstrap over 173 courts):** C+H2 +0.411 (+0.336 to +0.481); case type +0.433 (+0.357 to +0.503); difference -0.022 (-0.060 to +0.017) on 629 rows. Claimant rate 82.5%; C+H2 accuracy 74.4% against always-claimant 82.5%. AUROC C+H2 0.774 (0.726 to 0.817), case type 0.762, paired difference interval -0.025 to +0.050.

Dev reference (1,861 dev fully contested rows): C+H2 +0.261, case type +0.284, difference -0.024 (-0.045 to +0.001).

Canonical case type on all 1,499 contested rows (246 courts): MCC +0.497 (+0.445 to +0.548); accuracy 73.3% against always-claimant 66.2%.

Case type for new cases = the canonical model (fit on dev) applied to the category predicted by the dev categoriser from the v2 extract (amendment 1); 1,313 of 1,499 contested rows have an extract. Predicted category share among contested rows: small_claims_debt_recovery 56.1%; property_neighbor_disputes 40.7%; contract_disputes 2.8%; tenancy_disputes 0.4%.

Sensitivity, case type fit within the set on the predicted category, all contested: +0.506 (+0.446 to +0.564) on 1,313 rows.
Sensitivity, case type fit within the set on the predicted category, fully contested (answered): +0.433 (+0.357 to +0.503) on 629 rows.

InLegalBERT (frozen, dev-trained on the dev contested rows, head 512 window, v2 extract), all contested: MCC +0.569 (+0.516 to +0.622); minus case type +0.059 (+0.004 to +0.118); 1,313 rows, 237 courts; accuracy 80.6% against always-claimant 69.4%; predicts claimant on 64.0%.
InLegalBERT (frozen, dev-trained on the dev contested rows, head 512 window, v2 extract), fully contested (answered): MCC +0.344 (+0.251 to +0.429); minus case type -0.089 (-0.170 to -0.013); minus C+H2 -0.067 (-0.148 to +0.012); 629 rows, 173 courts; accuracy 79.7% against always-claimant 82.5%; predicts claimant on 79.3%.

DESCRIPTIVE, rows passing the rule-based approximation of the dev admission gate (G1 to G6, scripts/h1_gate.py), fully contested (answered), C+H2 minus case type: difference -0.025 (-0.063 to +0.013) on 413 rows, 148 courts; C+H2 +0.429 (+0.342 to +0.506); case type +0.454.
DESCRIPTIVE, rows passing the rule-based approximation of the dev admission gate (G1 to G6, scripts/h1_gate.py), all contested, InLegalBERT minus case type: difference +0.057 (-0.008 to +0.126) on 1,009 rows, 224 courts.
DESCRIPTIVE, rows passing the rule-based approximation of the dev admission gate (G1 to G6, scripts/h1_gate.py), fully contested (answered), InLegalBERT minus case type: difference -0.104 (-0.203 to -0.006) on 413 rows, 148 courts.

Secondary rows from the frozen E1 code (procedure-only and TF-IDF fit on dev; within-set court-grouped sensitivity rows):

| model | subset | rows | contested MCC (95% CI) | clusters |
|---|---|---|---|---|
| procedure-only (AP/Telangana-trained) | all contested | 1,499 | +0.620 (+0.568 to +0.668) | 246 |
| procedure-only (AP/Telangana-trained) | fully contested | 675 | +0.000 (+0.000 to +0.000) | 177 |
| procedure-only (within the state, court-grouped CV) | all contested | 1,499 | +0.591 (+0.527 to +0.649) | 246 |
| procedure-only (within the state, court-grouped CV) | fully contested | 675 | +0.024 (-0.058 to +0.125) | 177 |
| case type (metadata code, within the state, court-grouped CV) | all contested | 1,499 | +0.000 (+0.000 to +0.000) | 246 |
| case type (metadata code, within the state, court-grouped CV) | fully contested | 675 | +0.000 (+0.000 to +0.000) | 177 |
| TF-IDF+LR on v3 extracts (AP/Telangana-trained) | all contested | 1,498 | +0.521 (+0.468 to +0.573) | 246 |
| TF-IDF+LR on v3 extracts (AP/Telangana-trained) | fully contested | 675 | +0.389 (+0.309 to +0.460) | 177 |
| TF-IDF+LR on v3 extracts (within the state, court-grouped CV) | all contested | 1,498 | +0.516 (+0.463 to +0.567) | 246 |
| TF-IDF+LR on v3 extracts (within the state, court-grouped CV) | fully contested | 675 | +0.382 (+0.305 to +0.451) | 177 |

Case type here uses the categoriser's predicted category (amendment 1); the metadata-code row of E1 is degenerate because every new case carries the single code OS; layers, ending mix and base rates are in docs/paper/H1_TAGS.md. Descriptive and scored once; no tuning on this set.
