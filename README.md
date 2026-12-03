# Industrial Predictive Maintenance with MetroPT-3

A retrospective, leakage-aware predictive maintenance benchmark and educational research prototype that ranks 24-hour documented air-leak risk for one railway compressor. It uses trailing sensor windows, chronological partitions, scikit-learn models and a six-section Streamlit dashboard.

## Reproduce on Windows

Run from the project root with Python 3.14.4.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python download_data.py
& $python pipeline.py
& $python experiment.py train
& $python experiment.py evaluate
& $python figures.py
& $python -m unittest -v
& $python verify_dashboard.py
& $python -m streamlit run app.py --server.address 127.0.0.1
```

The training and evaluation commands protect the existing frozen baseline against overwrite. Use a fresh checkout and regenerate the official inputs to repeat the original experiment. The artifact loader expects the fixed local file produced by this project. Serialized Python objects must come from a trusted local run.

## Measured baseline

| Partition | Negative | Positive | Documented events |
| --- | ---: | ---: | ---: |
| Training | 2,059 | 152 | 2 |
| Validation | 531 | 96 | 1 |
| Held-out test | 655 | 64 | 1 |

Validation average precision was 0.15311 for Dummy, 0.15320 for logistic regression, 0.51968 for random forest, and 0.57860 for histogram gradient boosting. The latter was frozen at a validation-selected threshold of 0.095913 under a 5% validation false-positive-rate cap.

On the held-out test, average precision was 0.07862 and ROC-AUC was 0.43783. At the selected threshold TN/FP/FN/TP were 581/74/62/2. The first alert for E04 arrived 14.5 hours before its reported onset, with 41 false-alert episodes. At threshold 0.5 the event was missed. The one-event test offers limited evidence of transferable early warning.

## Files

- `download_data.py` verifies and extracts the official archive.
- `events.csv` records the operator intervals from UCI.
- `pipeline.py` audits sensor records, assigns labels and builds timestamp-aware features and the exclusion manifest.
- `experiment.py` trains, selects, freezes and evaluates the baseline.
- `figures.py` generates development EDA and descriptive held-out error plots.
- `app.py` serves historical sensor views, risk scores, evaluation, diagnostics and reports.
- `test_pipeline.py` checks labels, features, chronology, metrics and artifact consistency.

Read the [solution manual](SOLUTION_MANUAL.md), [data card](DATA_CARD.md), [model card](MODEL_CARD.md), [project summary](PROJECT_SUMMARY.md) and [publication checklist](PUBLICATION_CHECKLIST.md).

## Data and licensing

Davari, N., Veloso, B., Ribeiro, R., & Gama, J. (2021). MetroPT-3 Dataset. UCI Machine Learning Repository. DOI [10.24432/C5VW3R](https://doi.org/10.24432/C5VW3R). Data license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original project code is available under the [MIT License](LICENSE). The dataset remains separately licensed under CC BY 4.0.

## Phase II scientific audit

The benchmark has weak held-out generalization. Always-negative accuracy was 91.10% with zero recall. See the [scientific audit](SCIENTIFIC_AUDIT.md) for exclusion accounting, coverage and the full comparison.
