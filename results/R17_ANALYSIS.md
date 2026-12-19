# R17: extra InLegalBERT seeds and the LoRA fine-tuned LLM (dev fully contested rows unless stated)

**InLegalBERT on descriptions, fully contested (n 1861):** seed 11 MCC +0.338, minus case type +0.045 (-0.003 to +0.097); seed 12 MCC +0.341, minus case type +0.048 (-0.000 to +0.097); seed 13 MCC +0.333, minus case type +0.040 (-0.002 to +0.086).
  Three-seed majority vote MCC +0.339, minus case type +0.046 (-0.003 to +0.101); per-seed differences range +0.040 to +0.048, mean +0.044.
  Non-debt rows (n 496): mean-probability AUROC 0.623, minus case type +0.095 (+0.023 to +0.177).
**InLegalBERT on extracts, fully contested (n 1861):** seed 11 MCC +0.194, minus case type -0.100 (-0.140 to -0.059); seed 12 MCC +0.205, minus case type -0.088 (-0.131 to -0.045); seed 13 MCC +0.193, minus case type -0.101 (-0.168 to -0.037).
  Three-seed majority vote MCC +0.208, minus case type -0.086 (-0.129 to -0.040); per-seed differences range -0.101 to -0.088, mean -0.096.
  Non-debt rows (n 496): mean-probability AUROC 0.511, minus case type -0.017 (-0.092 to +0.069).

**LoRA-tuned Qwen2.5-1.5B, dev fully contested (n 1861):** MCC +0.197, case type +0.293, difference -0.097 (-0.139 to -0.052), one-sided 95% upper -0.059, p 0.0001; accuracy 74.6%, predicted-claimant share 76.4%; AUROC 0.686 (minus case type +0.008, -0.032 to +0.045).
  Non-debt (n 496): MCC +0.040 vs case type +0.081, difference -0.040 (-0.133 to +0.054); AUROC 0.536, minus case type +0.008 (-0.052 to +0.084).
  Held-out heldout_apts fully contested (n 629, 173 courts, dev threshold 0.48): MCC +0.293, case type +0.433, difference -0.140 (-0.222 to -0.062), one-sided 95% upper -0.074, p 0.0002.
  Held-out heldout_apts2 fully contested (n 1337, 187 courts, dev threshold 0.48): MCC +0.270, case type +0.383, difference -0.113 (-0.171 to -0.056), one-sided 95% upper -0.065, p 0.0002.
