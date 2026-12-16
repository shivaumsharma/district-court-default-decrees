# Frontier check, held-out result (registration osf.io/3xvcd; FREEZE.md v1)

Rows 1966; baseline (case type) MCC +0.400. MCC of the model's boolean answer, no threshold tuning; parse failures count as wrong; court-cluster paired bootstrap, 10000 replicates, seed 11.

## Primary (parse failures counted wrong): n 1966, 212 courts, baseline +0.400

* nvidia_nemotron_3_ultra: MCC A +0.272 (+0.215 to +0.327), B +0.262 (+0.211 to +0.312); A minus baseline -0.129 (-0.196 to -0.059); B minus baseline -0.138 (-0.205 to -0.071); A minus B +0.009 (-0.027 to +0.047); agreement with baseline A 74.3%, B 71.1%; beats case type in A (lower 95% limit above 0): False.

## Excluding rows with any parse failure: n 1894, 209 courts, baseline +0.405

* nvidia_nemotron_3_ultra: MCC A +0.311 (+0.247 to +0.370), B +0.287 (+0.230 to +0.339); A minus baseline -0.095 (-0.166 to -0.023); B minus baseline -0.118 (-0.190 to -0.048); A minus B +0.024 (-0.012 to +0.061); agreement with baseline A 75.6%, B 71.9%; beats case type in A (lower 95% limit above 0): False.

## Incomplete (not scored)

Not scored, reported as incomplete: {'groq_gpt_oss_120b': {'A': 54, 'B': 53}} rows cached per condition of 1966.

## Parse failures (strict), finish reasons and ids

Strict parse failures: {'nvidia_nemotron_3_ultra|A': 40, 'nvidia_nemotron_3_ultra|B': 37}. Rows recoverable by a lenient parse (exploratory, not used): {'nvidia_nemotron_3_ultra|A': 0, 'nvidia_nemotron_3_ultra|B': 0}. Finish reason not 'stop': {'nvidia_nemotron_3_ultra|A': 41, 'nvidia_nemotron_3_ultra|B': 38}. Returned model id differs from requested: {'nvidia_nemotron_3_ultra|A': 0, 'nvidia_nemotron_3_ultra|B': 0}.
