# S1: party-swap test of the held-out non-debt result (sarvam-105b, frozen H1/H2 prompt; entry S1 of the registration)

Planned rows 577; without a swapped answer 0. Dev threshold 0.75 (answer claimant if the claimant probability is above it; swapped probability mapped back as 1 minus p).

## pooled (n 577, 134 courts, claimant rate 62.2%)

* MCC unswapped +0.189 (+0.144 to +0.228); swapped mapped back +0.031 (-0.064 to +0.122); case type +0.030.
* Unswapped minus case type +0.159 (+0.068 to +0.266); swapped minus case type +0.001 (-0.083 to +0.080); swapped minus unswapped -0.158 (-0.265 to -0.057).
* Thresholded answer unchanged by the swap on 88.7% of rows; the model's own yes/no is consistent (negated) on 33.3%; predicted-claimant share 6.4% unswapped, 8.0% swapped.
* AUROC: unswapped 0.624 (0.572 to 0.676); swapped_mapped_back 0.495 (0.456 to 0.536); case_type 0.519 (0.491 to 0.548). Differences: swapped_minus_case_type -0.024 (-0.067 to +0.020); unswapped_minus_case_type +0.105 (+0.036 to +0.171); swapped_minus_unswapped -0.129 (-0.200 to -0.057).

## H1 (n 193, 90 courts, claimant rate 58.0%)

* MCC unswapped +0.139 (+0.066 to +0.189); swapped mapped back -0.023 (-0.174 to +0.131); case type +0.087.
* Unswapped minus case type +0.052 (+0.000 to +0.135); swapped minus case type -0.110 (-0.232 to +0.043); swapped minus unswapped -0.161 (-0.297 to -0.011).
* Thresholded answer unchanged by the swap on 93.8% of rows; the model's own yes/no is consistent (negated) on 33.2%; predicted-claimant share 2.6% unswapped, 6.7% swapped.
* AUROC: unswapped 0.615 (0.537 to 0.694); swapped_mapped_back 0.467 (0.398 to 0.539); case_type 0.508 (0.469 to 0.547). Differences: swapped_minus_case_type -0.041 (-0.119 to +0.038); unswapped_minus_case_type +0.107 (+0.012 to +0.204); swapped_minus_unswapped -0.148 (-0.256 to -0.039).

## H2 (n 384, 115 courts, claimant rate 64.3%)

* MCC unswapped +0.205 (+0.145 to +0.255); swapped mapped back +0.054 (-0.062 to +0.158); case type +0.008.
* Unswapped minus case type +0.197 (+0.072 to +0.337); swapped minus case type +0.046 (-0.046 to +0.132); swapped minus unswapped -0.151 (-0.287 to -0.027).
* Thresholded answer unchanged by the swap on 86.2% of rows; the model's own yes/no is consistent (negated) on 33.3%; predicted-claimant share 8.3% unswapped, 8.6% swapped.
* AUROC: unswapped 0.628 (0.567 to 0.689); swapped_mapped_back 0.511 (0.452 to 0.570); case_type 0.525 (0.489 to 0.560). Differences: swapped_minus_case_type -0.014 (-0.073 to +0.045); unswapped_minus_case_type +0.103 (+0.021 to +0.187); swapped_minus_unswapped -0.117 (-0.211 to -0.025).

**Registered reading rule:** the gain survives the swap iff the lower limit of swapped-minus-case-type MCC (pooled) is above zero: lower limit -0.083 -> DOES NOT SURVIVE.

Caveat: swapped text is not a natural judgment; a failure shows dependence on the party words, not that the model reads nothing.
