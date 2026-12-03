# Implementation and verification summary

The project implements end-to-end acquisition, validation, chronological feature generation, supervised model comparison, frozen held-out evaluation and a six-section Streamlit dashboard for MetroPT-3. The input archive and PDF, data audit, complete feature manifest, model artifact, evaluation JSON, predictions, event CSV, nine EDA figures and diagnostic plots are reproducible local outputs.

Python 3.14.4 and Git 2.54.0.windows.1 were verified. Windows dependencies installed successfully with NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, Streamlit 1.68.0, Matplotlib 3.11.2 and joblib 1.6.0. The requirements file also pins the resolved transitive dependencies.

| Model | Validation AP | Fit seconds | Validation inference seconds | Estimator bytes |
| --- | ---: | ---: | ---: | ---: |
| Dummy | 0.15311 | 0.187 | 0.004 | 3,421 |
| Logistic regression | 0.15320 | 0.086 | 0.004 | 6,927 |
| Random forest | 0.51968 | 0.354 | 0.041 | 459,229 |
| Histogram gradient boosting | 0.57860 | 4.893 | 0.006 | 254,904 |

The selected threshold gave 4.52% validation FPR and 11.30% held-out FPR. The held-out set contains one distinct documented event. At the selected threshold the model detected it with 14.5 hours of lead time, but missed 62 of 64 positive windows and generated 41 false-alert episodes. Full metrics are in the [model card](MODEL_CARD.md).

The validation permutation AP decreases were highest for H1 maximum (0.104), H1 range (0.078), oil temperature minimum (0.063), TP3 maximum (0.061), and motor current maximum (0.051). Pressure summaries lead this subset, followed by temperature and current. This comparison ranks observed feature effects rather than measuring the independent contribution of each sensor family. The importance CSV also includes standardized logistic coefficients and forest impurity importance.

At the selected threshold, false-positive windows had a median window-mean motor current of 1.984 A, compared with 1.983 A for true negatives. Their median TP3 standard deviations were 0.570 and 0.581 bar. Missed and alerted positive windows had median window-mean motor current of 4.513 and 3.285 A, and median window-mean oil temperature of 72.446 °C and 69.216 °C. Only two positive windows alerted, so their summaries are especially unstable. Diagnostics include illustrative traces for false positives, false negatives and documented warning periods. Feature eligibility excludes long gaps, but these comparisons cannot separate operating mode shifts from incomplete event reporting.

The unit and artifact suite passed 10 tests with zero failures and zero skips in 0.444 seconds. All six dashboard sections passed Streamlit AppTest and the test timestamp score matched the stored prediction to five-decimal display precision. A loopback server health check passed. Visual browser inspection and screenshots remain unverified. Historical eligible timestamp selection is the dashboard input route.

The project is prepared locally. Ownership confirmation for the proposed MIT code license and separate publication approval are pending.

## Phase II scientific audit

Phase II replay reproduced every window inclusion and exclusion. Internal negative-horizon gaps dominated the 16,907 exclusions. No model optimization was performed. See the [scientific audit](SCIENTIFIC_AUDIT.md) for the comparison and evidence of operating-regime differences.
The Phase II suite passed 12 tests in 0.444 seconds with zero failures and zero skips. Streamlit AppTest passed all six sections and reproduced the stored test score to display precision. Browser visual inspection and screenshot capture were not performed.
