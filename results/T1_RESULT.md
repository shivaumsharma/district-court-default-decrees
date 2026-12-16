# T1: threshold-matched comparison, calibration, agreement (entry T1; CPU only; stored predictions)

Thresholds (maximise MCC on dev fully contested out-of-fold probabilities, grid 0.05-0.95): prompt 0.75 (registered), TF-IDF 0.53 (dev OOF MCC +0.296; at 0.5 +0.279), case type 0.40 (dev OOF MCC +0.293; at 0.5 +0.293).

## H1+H2 (n 1966, 212 courts, claimant rate 84.7%)

* MCC at matched thresholds: prompt +0.391 (+0.342 to +0.436); case_type +0.400 (+0.349 to +0.447); tfidf +0.395 (+0.336 to +0.448); at default 0.5: case_type_at_0.5 +0.400; tfidf_at_0.5 +0.397.
* Differences: prompt minus case type -0.009 (-0.035 to +0.017, upper +0.013); tfidf minus case type -0.005 (-0.044 to +0.024, upper +0.021); tfidf minus prompt +0.004 (-0.033 to +0.037, upper +0.033).
* Predicted-claimant share: prompt 66.6%; case_type 71.2%; tfidf 69.4%.
* Brier: prompt_raw 0.1415 (0.1272 to 0.1559); prompt_recalibrated_on_dev 0.1181 (0.1025 to 0.1343); case_type 0.1805 (0.1653 to 0.1959); tfidf 0.1474 (0.1325 to 0.1632); dev_base_rate 0.1297 (0.1123 to 0.1475).
* Brier minus case type: prompt_raw -0.0390 (-0.0518 to -0.0266); prompt_recalibrated_on_dev -0.0624 (-0.0764 to -0.0492); tfidf -0.0331 (-0.0408 to -0.0224); dev_base_rate -0.0507 (-0.0659 to -0.0363).
* Brier minus constant dev base rate: prompt_raw +0.0117 (-0.0008 to +0.0241); prompt_recalibrated_on_dev -0.0116 (-0.0153 to -0.0079); case_type +0.0507 (+0.0363 to +0.0659); tfidf +0.0177 (+0.0026 to +0.0342).
* Log loss: prompt_raw 0.440; prompt_recalibrated_on_dev 0.381; case_type 0.551; tfidf 0.457; dev_base_rate 0.428.
* Agreement: prompt_equals_case_type (tuned thresholds) 92.3%; prompt_equals_case_type (case type at 0.5) 92.3%; prompt_equals_tfidf 90.3%; tfidf_equals_case_type 96.4%; share_of_prompt_claimant_answers_where_case_type_also_claimant 97.6%; case_type_claimant_share 71.2%; prompt_claimant_share 66.6%.

## H1 (n 629, 173 courts, claimant rate 82.5%)

* MCC at matched thresholds: prompt +0.411 (+0.336 to +0.482); case_type +0.433 (+0.358 to +0.504); tfidf +0.387 (+0.305 to +0.462); at default 0.5: case_type_at_0.5 +0.433; tfidf_at_0.5 +0.399.
* Differences: prompt minus case type -0.022 (-0.060 to +0.017, upper +0.010); tfidf minus case type -0.047 (-0.079 to -0.019, upper -0.023); tfidf minus prompt -0.025 (-0.073 to +0.022, upper +0.015).
* Predicted-claimant share: prompt 64.5%; case_type 69.6%; tfidf 68.2%.
* Brier: prompt_raw 0.1446 (0.1233 to 0.1657); prompt_recalibrated_on_dev 0.1310 (0.1080 to 0.1536); case_type 0.1802 (0.1609 to 0.1999); tfidf 0.1499 (0.1315 to 0.1683); dev_base_rate 0.1453 (0.1193 to 0.1714).
* Brier minus case type: prompt_raw -0.0356 (-0.0546 to -0.0165); prompt_recalibrated_on_dev -0.0492 (-0.0717 to -0.0268); tfidf -0.0303 (-0.0375 to -0.0224); dev_base_rate -0.0350 (-0.0602 to -0.0097).
* Brier minus constant dev base rate: prompt_raw -0.0006 (-0.0238 to +0.0219); prompt_recalibrated_on_dev -0.0142 (-0.0206 to -0.0081); case_type +0.0350 (+0.0097 to +0.0602); tfidf +0.0046 (-0.0184 to +0.0284).
* Log loss: prompt_raw 0.447; prompt_recalibrated_on_dev 0.412; case_type 0.550; tfidf 0.463; dev_base_rate 0.467.
* Agreement: prompt_equals_case_type (tuned thresholds) 94.0%; prompt_equals_case_type (case type at 0.5) 94.0%; prompt_equals_tfidf 91.6%; tfidf_equals_case_type 96.7%; share_of_prompt_claimant_answers_where_case_type_also_claimant 99.3%; case_type_claimant_share 69.6%; prompt_claimant_share 64.5%.

## H2 (n 1337, 187 courts, claimant rate 85.7%)

* MCC at matched thresholds: prompt +0.380 (+0.321 to +0.434); case_type +0.383 (+0.319 to +0.442); tfidf +0.400 (+0.329 to +0.465); at default 0.5: case_type_at_0.5 +0.383; tfidf_at_0.5 +0.396.
* Differences: prompt minus case type -0.003 (-0.035 to +0.032, upper +0.026); tfidf minus case type +0.017 (-0.030 to +0.054, upper +0.050); tfidf minus prompt +0.020 (-0.023 to +0.059, upper +0.054).
* Predicted-claimant share: prompt 67.6%; case_type 72.0%; tfidf 70.0%.
* Brier: prompt_raw 0.1400 (0.1246 to 0.1555); prompt_recalibrated_on_dev 0.1120 (0.0967 to 0.1281); case_type 0.1806 (0.1644 to 0.1973); tfidf 0.1462 (0.1301 to 0.1640); dev_base_rate 0.1225 (0.1054 to 0.1402).
* Brier minus case type: prompt_raw -0.0406 (-0.0551 to -0.0265); prompt_recalibrated_on_dev -0.0685 (-0.0839 to -0.0543); tfidf -0.0344 (-0.0439 to -0.0214); dev_base_rate -0.0581 (-0.0746 to -0.0428).
* Brier minus constant dev base rate: prompt_raw +0.0175 (+0.0037 to +0.0315); prompt_recalibrated_on_dev -0.0104 (-0.0145 to -0.0065); case_type +0.0581 (+0.0428 to +0.0746); tfidf +0.0238 (+0.0077 to +0.0427).
* Log loss: prompt_raw 0.436; prompt_recalibrated_on_dev 0.366; case_type 0.551; tfidf 0.455; dev_base_rate 0.410.
* Agreement: prompt_equals_case_type (tuned thresholds) 91.5%; prompt_equals_case_type (case type at 0.5) 91.5%; prompt_equals_tfidf 89.7%; tfidf_equals_case_type 96.3%; share_of_prompt_claimant_answers_where_case_type_also_claimant 96.9%; case_type_claimant_share 72.0%; prompt_claimant_share 67.6%.

## H1+H2 non-debt (n 577, 134 courts, claimant rate 62.2%)

* MCC at matched thresholds: prompt +0.189 (+0.144 to +0.228); case_type +0.030 (-0.062 to +0.107); tfidf +0.109 (+0.046 to +0.159); at default 0.5: case_type_at_0.5 +0.030; tfidf_at_0.5 +0.132.
* Differences: prompt minus case type +0.159 (+0.068 to +0.266, upper +0.247); tfidf minus case type +0.078 (-0.015 to +0.175, upper +0.159); tfidf minus prompt -0.081 (-0.152 to -0.016, upper -0.026).
* Predicted-claimant share: prompt 6.4%; case_type 1.9%; tfidf 4.2%.
* Brier: prompt_raw 0.2402 (0.2265 to 0.2540); prompt_recalibrated_on_dev 0.2519 (0.2290 to 0.2739); case_type 0.3787 (0.3584 to 0.4000); tfidf 0.3085 (0.2938 to 0.3237); dev_base_rate 0.2897 (0.2610 to 0.3166).
* Brier minus case type: prompt_raw -0.1384 (-0.1655 to -0.1133); prompt_recalibrated_on_dev -0.1267 (-0.1705 to -0.0854); tfidf -0.0702 (-0.0828 to -0.0582); dev_base_rate -0.0889 (-0.1385 to -0.0423).
* Brier minus constant dev base rate: prompt_raw -0.0495 (-0.0799 to -0.0173); prompt_recalibrated_on_dev -0.0378 (-0.0457 to -0.0296); case_type +0.0889 (+0.0423 to +0.1385); tfidf +0.0188 (-0.0208 to +0.0594).
* Log loss: prompt_raw 0.672; prompt_recalibrated_on_dev 0.705; case_type 0.989; tfidf 0.824; dev_base_rate 0.829.
* Agreement: prompt_equals_case_type (tuned thresholds) 93.8%; prompt_equals_case_type (case type at 0.5) 93.8%; prompt_equals_tfidf 91.5%; tfidf_equals_case_type 96.0%; share_of_prompt_claimant_answers_where_case_type_also_claimant 16.2%; case_type_claimant_share 1.9%; prompt_claimant_share 6.4%.

**Registered reading rule:** TF-IDF minus case type at matched thresholds (pooled) -0.044 to +0.024 -> interval includes zero or lies below it: the fixed-threshold null for TF-IDF stands.
