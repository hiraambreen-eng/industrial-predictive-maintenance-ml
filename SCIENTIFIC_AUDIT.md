# Scientific audit of the frozen MetroPT-3 baseline

Run `.\.venv\Scripts\python.exe audit.py` from the project root after reproducing the original artifacts. This read-only replay reproduced the coarse reason for every frozen candidate and matched the eligible timestamps, order and labels. The evaluation JSON SHA-256 is `0f9b11558cbb8bdf184b40b508e255f8a7eb410830b054774c0dcafaeb741803`.

| Reason | Exclusive train | Exclusive validation | Exclusive test | Overlap train | Overlap validation | Overlap test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Partition boundary | 100 | 100 | 100 | 100 | 100 | 100 |
| Active failure touches history | 131 | 215 | 23 | 131 | 215 | 23 |
| Recovery touches history | 163 | 96 | 96 | 200 | 100 | 100 |
| Fewer than 288 observations | 2,326 | 377 | 1,165 | 2,357 | 495 | 1,193 |
| Invalid historical sensor values | 0 | 0 | 0 | 0 | 0 | 0 |
| Lookback edge gap | 140 | 35 | 77 | 801 | 178 | 439 |
| Internal lookback gap | 138 | 35 | 100 | 267 | 57 | 152 |
| Incomplete negative horizon endpoint or no future sample | 1,448 | 232 | 652 | 2,083 | 437 | 1,164 |
| Internal negative-horizon gap | 4,959 | 1,163 | 3,036 | 8,430 | 1,959 | 4,918 |
| **Total excluded** | **9,405** | **2,253** | **5,249** | | | |

Exclusive assignment uses the first applicable row in the table. Overlap columns count flags independently for every candidate and are not additive. There was no separate uncertain interval rule beyond the stated future observability and failure or recovery exclusions. Of 20,464 candidates, 16,907 (82.62%) were excluded. The modal interval was 10 seconds. The 80% criterion is 288 samples per hour, and a gap longer than 60 seconds invalidates the relevant timestamp span. A single gap can disqualify many successive negative horizons. Documented onsets provide positive target evidence even if future logging is incomplete, so exposure eligibility is asymmetric. This limits comparisons and may raise positive prevalence in the eligible set.

The 3,557 eligible windows represent 37.052 equivalent monitoring days across the three splits. The training, validation and test contributions are 23.031, 6.531 and 7.490 days. Equivalent days count one quarter-hour per eligible prediction and should not be interpreted as continuous uptime. All 64 held-out positives mapped to E04, from July 14 22:30 to July 15 14:15. An onset must be strictly after prediction and at most 24 hours away. The 41 false-alert episodes are runs of false-positive predictions exactly 15 minutes apart. Missing slots or intervening other predictions break a run. The rate is 41 / 7.489583 = 5.474 per equivalent test day.

## Methodology review

Historical values use timestamps at or before prediction, including the inclusive trailing boundary. Partition guards apply to both the historical window and the prediction horizon. Train-fitted imputers and logistic scaling remain inside scikit-learn pipelines. Balanced weights use training labels only. Estimator selection uses validation average precision. The operating threshold uses validation F1 under the 5% FPR cap, before test scoring. Sensor features are statistics and forward-held digital durations. The feature code computes an intermediate pressure difference that is discarded before constructing the 94-column model vector. The feature dictionary uses source sensor units; analog slope specifically has those units per minute.

No eligibility implementation defect explaining the exclusion rate was found. The 60-second rule is a strict engineering choice, and eligibility only verifies recorded timestamps and documented onsets. It does not confirm physical equipment health. The positive windows overlap and represent two training events, one validation event and one test event. Window counts do not provide independent failure evidence.

## Majority baseline and generalization

| Held-out metric | Always negative | Frozen operating threshold |
| --- | ---: | ---: |
| TN / FP / FN / TP | 655 / 0 / 64 / 0 | 581 / 74 / 62 / 2 |
| Accuracy | 91.10% | 81.08% |
| Balanced accuracy | 50.00% | 45.91% |
| Precision | Undefined | 2.63% |
| Recall | 0.00% | 3.13% |
| Specificity | 100.00% | 88.70% |
| F1 | 0 | 0.0286 |
| ROC-AUC | 0.50000 | 0.43783 |
| Average precision | 0.08901 | 0.07862 |

The constant score baseline misses the event while obtaining higher accuracy from the majority class. The frozen model produces one warning at a substantial alert cost. Its ranking metrics are below the constant score baseline.

Across eligible positive windows, event medians for window-mean current were E01 0.040 A, E02 2.074 A, E03 1.797 A and E04 4.507 A. Corresponding median oil-temperature means were 49.450, 66.903, 64.139 and 72.424 °C. Median DV_eletric active fractions were 0.000, 0.124, 0.113 and 0.378. Training and test overall median window-mean oil temperatures were 58.539 and 65.867 °C. These differences show that the eligible July warning observations operated in a different signal regime. They do not identify the leak mechanism.

Training has 156 feature pairs with absolute Pearson correlation at least 0.95. Redundancy, model complexity relative to two independent training failures, imbalance, selection from gap-limited coverage and possible unreported failures are plausible contributors. This retrospective comparison cannot isolate their effects. No new model search or July evaluation was run. With one development validation failure, another small comparison would provide limited evidence of transferable improvement.
