# Frozen model card

Histogram gradient boosting uses an imputer fitted on the training partition, training-only balanced weights, up to 80 iterations and 15 leaf nodes, with seed 42. The input contains 94 historical sensor features. The score ranks documented onset risk within 24 hours. It has not been probability-calibrated.

Validation average precision selected the model. The operating score cut-off is 0.09591302337629497. Threshold selection maximizes validation F1 among finite observed cut-offs with at most 5% validation FPR. The artifact was saved before held-out scoring.

| Held-out metric | 0.5 | Selected cut-off |
| --- | ---: | ---: |
| TN / FP / FN / TP | 620 / 35 / 64 / 0 | 581 / 74 / 62 / 2 |
| Accuracy | 0.8623 | 0.8108 |
| Balanced accuracy | 0.4733 | 0.4591 |
| Precision | 0 | 0.0263 |
| Recall | 0 | 0.0313 |
| Specificity | 0.9466 | 0.8870 |
| F1 | 0 | 0.0286 |
| FPR | 0.0534 | 0.1130 |
| FNR | 1.0000 | 0.9688 |
| ROC-AUC | 0.4378 | 0.4378 |
| Average precision | 0.0786 | 0.0786 |

The held-out positive prevalence was 0.0890. At the operating threshold one eligible event was detected and zero were missed, but 62 of 64 warning windows did not alert. At the default threshold the one event was missed. The earliest operating alert was July 15 at 00:00, 14.5 hours before onset. The 41 false-alert episodes correspond to 5.474 per equivalent eligible monitoring day. Adjacent false-positive predictions 15 minutes apart share an episode. Gaps or intervening non-false-alert windows break episodes.

The model is suitable for retrospective investigation and teaching. One machine, one test event, missing observation periods and incomplete failure reporting limit interpretation. Performance does not establish risk calibration, deployment readiness, remaining useful life or reliable safety decisions.

The 269,072-byte local artifact records package versions, input hashes, seed, features and validation comparison. Reloading reproduced test scores with absolute tolerance 10⁻¹².

## Phase II scientific audit

Compared with the always-negative baseline, the selected model had lower accuracy, balanced accuracy, AP and ROC-AUC. A small number of alerts detected the July event. The [scientific audit](SCIENTIFIC_AUDIT.md) documents coverage, event differences and the full comparison.
