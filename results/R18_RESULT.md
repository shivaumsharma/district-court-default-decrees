# R18: no-line prompt (arm Z) and clean-category dev rerun (arm C) (entry R18; sarvam-105b)

Dev fully contested rows 1861: case type MCC +0.293; old dev frozen prompt (outcome-aware category line) at 0.75: +0.284.
* Arm C at_registered_0.75 (threshold 0.75): MCC +0.269; minus case type -0.025 (-0.060 to +0.011); minus old dev prompt -0.016 (-0.042 to +0.014).
* Arm C at_own_tuned (threshold 0.54): MCC +0.274; minus case type -0.020 (-0.065 to +0.025); minus old dev prompt -0.011 (-0.051 to +0.029).
* Arm Z dev: tuned threshold 0.25 (dev MCC +0.175).

## Held-out (arm Z at its dev-tuned threshold)

* H1+H2 (n 1966): MCC Z +0.187, old prompt +0.391, case type +0.400; Z minus case type -0.213 (-0.278 to -0.148, upper -0.158); Z minus old -0.204 (-0.263 to -0.143); agreement with case type: Z 59.6%, old 92.3%; AUROC Z 0.649, old 0.763, case type 0.757.
* H1 (n 629): MCC Z +0.196, old prompt +0.411, case type +0.433; Z minus case type -0.238 (-0.334 to -0.140, upper -0.156); Z minus old -0.216 (-0.301 to -0.128); agreement with case type: Z 60.3%, old 94.0%; AUROC Z 0.664, old 0.774, case type 0.762.
* H2 (n 1337): MCC Z +0.184, old prompt +0.380, case type +0.383; Z minus case type -0.199 (-0.276 to -0.120, upper -0.132); Z minus old -0.196 (-0.265 to -0.125); agreement with case type: Z 59.2%, old 91.5%; AUROC Z 0.642, old 0.758, case type 0.755.
* H1+H2 non-debt (n 577): MCC Z +0.184, old prompt +0.189, case type +0.030; Z minus case type +0.154 (+0.029 to +0.285, upper +0.265); Z minus old -0.005 (-0.091 to +0.084); agreement with case type: Z 58.2%, old 93.8%; AUROC Z 0.592, old 0.624, case type 0.519.

**Registered reading rule (Z, pooled):** upper limit -0.158, lower limit -0.278 -> null not built in by the line: True; null an artefact of the line: False.
