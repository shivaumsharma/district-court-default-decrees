# R19 result: three seeds of the LoRA fine-tuned LLM (Qwen2.5-1.5B-Instruct) against case type

MCC minus case type, with paired court-cluster bootstrap (10,000 reps) 95% intervals and one-sided 95% upper limits. Threshold: chosen out of fold on dev for the dev row; one dev-wide threshold per seed for H1 and H2.

**Seed 11** (dev-wide threshold 0.48; run seconds 15249):
- dev fully contested (n 1861): MCC +0.197, case type +0.293, difference -0.097 (-0.139 to -0.052), one-sided 95% upper -0.059, p 0.0001
- H1 (n 629): MCC +0.293, case type +0.433, difference -0.140 (-0.222 to -0.062), one-sided 95% upper -0.074, p 0.0002
- H2 (n 1337): MCC +0.270, case type +0.383, difference -0.113 (-0.171 to -0.056), one-sided 95% upper -0.065, p 0.0002
- H1+H2 pooled (n 1966): MCC +0.279, case type +0.400, difference -0.122 (-0.166 to -0.080), one-sided 95% upper -0.086, p 0.0001

**Seed 12** (dev-wide threshold 0.49; run seconds 16698):
- dev fully contested (n 1861): MCC +0.209, case type +0.293, difference -0.084 (-0.141 to -0.024), one-sided 95% upper -0.033, p 0.0054
- H1 (n 629): MCC +0.292, case type +0.433, difference -0.141 (-0.225 to -0.057), one-sided 95% upper -0.070, p 0.0016
- H2 (n 1337): MCC +0.257, case type +0.383, difference -0.126 (-0.195 to -0.059), one-sided 95% upper -0.071, p 0.0006
- H1+H2 pooled (n 1966): MCC +0.269, case type +0.400, difference -0.131 (-0.182 to -0.080), one-sided 95% upper -0.088, p 0.0001

**Seed 13** (dev-wide threshold 0.35; run seconds 15599):
- dev fully contested (n 1861): MCC +0.195, case type +0.293, difference -0.098 (-0.163 to -0.030), one-sided 95% upper -0.042, p 0.0038
- H1 (n 629): MCC +0.213, case type +0.433, difference -0.220 (-0.321 to -0.120), one-sided 95% upper -0.136, p 0.0001
- H2 (n 1337): MCC +0.202, case type +0.383, difference -0.180 (-0.254 to -0.107), one-sided 95% upper -0.119, p 0.0001
- H1+H2 pooled (n 1966): MCC +0.206, case type +0.400, difference -0.195 (-0.263 to -0.130), one-sided 95% upper -0.140, p 0.0001

**dev fully contested:** mean difference over the three seeds -0.093, range -0.098 to -0.084.
**H1:** mean difference over the three seeds -0.167, range -0.220 to -0.140.
**H2:** mean difference over the three seeds -0.140, range -0.180 to -0.113.
**H1+H2 pooled:** mean difference over the three seeds -0.149, range -0.195 to -0.122.

**Reading rule (fixed before the runs):** statement 'clearly below case type' kept only if every seed's H1+H2 one-sided 95% upper limit is below 0. Upper limits: seed 11 -0.086, seed 12 -0.088, seed 13 -0.140. Result: **KEPT**.
