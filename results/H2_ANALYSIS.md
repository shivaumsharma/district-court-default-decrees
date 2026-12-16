# H2: second held-out AP/Telangana set (non-debt enlarged); analyses per the registration entry H2

Frozen-prompt threshold (dev) 0.75. H2 fully contested answered rows 1337 (187 courts); category counts {np.str_('contract_disputes'): 26, np.str_('property_neighbor_disputes'): 349, np.str_('small_claims_debt_recovery'): 953, np.str_('tenancy_disputes'): 9}.

**H2 fully contested: frozen prompt minus case type (MCC)** (n 1337, 187 courts, claimant rate 85.7%): MCC +0.380, case type +0.383, difference -0.003 (-0.035 to +0.032), one-sided 95% upper +0.026, p 0.8390, TOST p at 0.05 / 0.07 0.002 / 0.000.
**H2 non-debt: frozen prompt minus case type (MCC)** (n 384, 115 courts, claimant rate 64.3%): MCC +0.205, case type +0.008, difference +0.197 (+0.072 to +0.337), one-sided 95% upper +0.314, p 0.0004, TOST p at 0.05 / 0.07 0.992 / 0.978.
**H1+H2 fully contested (MCC)** (n 1966, 212 courts, claimant rate 84.7%): MCC +0.391, case type +0.400, difference -0.009 (-0.035 to +0.017), one-sided 95% upper +0.013, p 0.4620, TOST p at 0.05 / 0.07 0.001 / 0.000.
**H1+H2 non-debt (MCC)** (n 577, 134 courts, claimant rate 62.2%): MCC +0.189, case type +0.030, difference +0.159 (+0.068 to +0.266), one-sided 95% upper +0.247, p 0.0002, TOST p at 0.05 / 0.07 0.994 / 0.970.
**H2 non-debt four-shot minus case type (MCC, dev threshold 0.65)** (n 384): MCC +0.194, case type +0.008, difference +0.186 (+0.033 to +0.348), p 0.0142.
**H2 fully contested AUROC** (n 1337, 187 courts): z 0.758 (0.718 to 0.798); ct 0.755 (0.714 to 0.794); tf 0.807 (0.767 to 0.842). Differences: z minus ct +0.003 (-0.022 to +0.030); z minus tf -0.049 (-0.084 to -0.013).
**H2 non-debt AUROC** (n 384, 115 courts): z 0.628 (0.567 to 0.689); f 0.584 (0.520 to 0.649); ct 0.525 (0.489 to 0.560); tf 0.579 (0.514 to 0.645). Differences: z minus ct +0.103 (+0.021 to +0.187); z minus tf +0.049 (-0.041 to +0.141); f minus ct +0.059 (-0.018 to +0.138); f minus tf +0.006 (-0.089 to +0.099).
**H1+H2 non-debt AUROC** (n 577, 134 courts): z 0.624 (0.572 to 0.676); f 0.603 (0.552 to 0.654); ct 0.519 (0.491 to 0.548); tf 0.561 (0.508 to 0.615). Differences: z minus ct +0.105 (+0.036 to +0.171); z minus tf +0.064 (-0.013 to +0.139); f minus ct +0.083 (+0.024 to +0.142); f minus tf +0.042 (-0.033 to +0.115).

**Reading rules (registered):** main null replicated (upper limit below +0.05): True; non-debt AUROC lead confirmed: False.
