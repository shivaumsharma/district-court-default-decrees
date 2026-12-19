# Closed frontier model, held-out result (google/gemini-4-carbon via OpenRouter; registration E-OPENROUTER-HELDOUT)

Rows 983 per condition (fixed random half, id file sha256 11facc7f4fc6); conditions ['A']. MCC of the boolean answer, no threshold tuning; parse failures and errors count as wrong; court-cluster paired bootstrap, 10000 replicates, seed 11. Temperature sent as 0 (documented as ignored on this model); reasoning {'effort': 'medium', 'exclude': True}. Returned models: ['google/gemini-4-carbon'].

## Primary (parse failures counted wrong), pooled: n 983, 186 courts, case type +0.409

* Condition A: MCC +0.390 (+0.318 to +0.454); minus case type -0.019 (-0.099 to +0.054); agreement with case type 79.1%; beats case type (lower 95% limit above 0): False.

## Primary (parse failures counted wrong), H1: n 310, 137 courts, case type +0.451

* Condition A: MCC +0.327 (+0.178 to +0.459); minus case type -0.124 (-0.264 to +0.014); agreement with case type 77.1%; beats case type (lower 95% limit above 0): False.

## Primary (parse failures counted wrong), H2: n 673, 163 courts, case type +0.385

* Condition A: MCC +0.425 (+0.340 to +0.505); minus case type +0.041 (-0.046 to +0.126); agreement with case type 80.1%; beats case type (lower 95% limit above 0): False.

## Excluding rows with any parse failure: n 952, case type +0.420

* Condition A: MCC +0.457; minus case type +0.037 (-0.047 to +0.114).

Strict parse failures {'A': 31}; errors {'A': 0}; finish not stop {'A': 32}; recoverable by a lenient parse (exploratory, not used) {'A': 0}.

## Secondary: three ways to score against case type (as audit check 8; not the registered primary)

(1) probability > 0.75, the dev C+H2 threshold registered for Sarvam; (2) the model's own yes/no answer (the primary's rule); (3) AUROC of the probability. A row with no answer (or no probability, for 1) counts wrong in (1) and (2) and gets probability 0.5 in (3). Court-cluster paired bootstrap, 10000 replicates, seed 11. v2 labels: tag_rule_v2 on the raw text; rows it does not tag decreed or dismissed are left out.

### v1 labels: n 983, 186 courts, claimant 83.8%, case type MCC +0.409, AUROC 0.764

| condition | p > 0.75: MCC; minus case type (95% CI) | own yes/no: MCC; minus case type (95% CI) | AUROC; minus case type (95% CI) | no answer |
|---|---|---|---|---|
| A | +0.462; +0.053 (-0.014 to +0.114) | +0.390; -0.019 (-0.099 to +0.054) | 0.850; +0.085 (+0.051 to +0.118) | 31 |

### v2 labels: n 983, 186 courts, claimant 81.6%, case type MCC +0.444, AUROC 0.775

| condition | p > 0.75: MCC; minus case type (95% CI) | own yes/no: MCC; minus case type (95% CI) | AUROC; minus case type (95% CI) | no answer |
|---|---|---|---|---|
| A | +0.493; +0.049 (-0.020 to +0.112) | +0.408; -0.037 (-0.116 to +0.035) | 0.856; +0.082 (+0.051 to +0.111) | 31 |

## Probability equal to the claimant rate shown in the CASE TYPE line

| condition | line shown | answers with a probability | probability = shown rate | of which yes |
|---|---|---|---|---|
| A | yes | 952 | 56 (5.9%) | 56 |

