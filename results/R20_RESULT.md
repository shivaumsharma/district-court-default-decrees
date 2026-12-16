# R20: hint-only (arm H) and party swap without the hint (arm W) (entry R20; sarvam-105b)

## Arm H: hint-only (dev-tuned threshold 0.65, dev MCC +0.293)

* H1+H2 (n 1966): MCC hint-only +0.400, frozen prompt +0.391, case type +0.400; frozen minus hint-only -0.009 (-0.035 to +0.017); hint-only minus case type +0.000 (+0.000 to +0.000); hint-only agrees with case type on 100.0% of rows (frozen prompt 92.3%); AUROC hint-only 0.758, frozen 0.763, case type 0.757.
* H1 (n 629): MCC hint-only +0.433, frozen prompt +0.411, case type +0.433; frozen minus hint-only -0.022 (-0.060 to +0.017); hint-only minus case type +0.000 (+0.000 to +0.000); hint-only agrees with case type on 100.0% of rows (frozen prompt 94.0%); AUROC hint-only 0.763, frozen 0.774, case type 0.762.
* H2 (n 1337): MCC hint-only +0.383, frozen prompt +0.380, case type +0.383; frozen minus hint-only -0.003 (-0.035 to +0.032); hint-only minus case type +0.000 (+0.000 to +0.000); hint-only agrees with case type on 100.0% of rows (frozen prompt 91.5%); AUROC hint-only 0.755, frozen 0.758, case type 0.755.

**Registered reading rule (H, pooled):** frozen minus hint-only interval -0.035 to +0.017: inside the +/-0.05 margin: True; text adds something (lower limit above +0.05): False.

## Arm W: party swap without the hint (arm Z threshold 0.25; swapped probability mapped back as 1 minus p)

* pooled (n 577): MCC unswapped no-line +0.184, swapped no-line -0.102, case type +0.030; unswapped minus case type +0.154 (+0.029 to +0.285); swapped minus case type -0.132 (-0.233 to -0.026); swapped minus unswapped -0.286 (-0.409 to -0.153); answer unchanged by the swap on 37.3% of rows; AUROC unswapped 0.592, swapped 0.496.
* H1 (n 193): MCC unswapped no-line +0.145, swapped no-line -0.123, case type +0.087; unswapped minus case type +0.058 (-0.075 to +0.218); swapped minus case type -0.210 (-0.338 to -0.050); swapped minus unswapped -0.267 (-0.458 to -0.068); answer unchanged by the swap on 38.3% of rows; AUROC unswapped 0.592, swapped 0.437.
* H2 (n 384): MCC unswapped no-line +0.207, swapped no-line -0.090, case type +0.008; unswapped minus case type +0.199 (+0.039 to +0.366); swapped minus case type -0.098 (-0.230 to +0.037); swapped minus unswapped -0.297 (-0.448 to -0.136); answer unchanged by the swap on 36.7% of rows; AUROC unswapped 0.591, swapped 0.526.

**Registered reading rule (W, pooled):** lower limit of swapped minus case type -0.233 -> the no-line gain DOES NOT SURVIVE the swap.

Caveats stated in advance: swapped text is not a natural judgment; a failure shows dependence on the party words, not that the model reads nothing.
