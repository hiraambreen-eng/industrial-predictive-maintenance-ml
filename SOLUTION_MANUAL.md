# Solution manual

## Follow one prediction

Start with the CSV loaded by `pandas.read_csv`. A DataFrame is a table with named columns. `pipeline.load` keeps the 15 named signal columns, parses timestamps and makes them the index. A NumPy array exposes the numeric values for efficient window calculations. The original source index is only audited.

`build` evaluates timestamps every 15 minutes. For each time t, NumPy binary search locates measurements between t minus 60 minutes and t, inclusive. It checks for at least 288 samples at the measured 10-second cadence, all finite values, and no internal or endpoint gap above 60 seconds. A zero label additionally requires a future timestamp span without a gap above 60 seconds and an observation within 60 seconds of the end of the horizon. An independently documented onset supplies positive target evidence even if future sensor logging has a gap. No future sensor values are used as features.

`classify` returns one when t < event start ≤ t + 24 hours. A feature window touching an active failure or its 24-hour recovery buffer is excluded. Each partition contains the entire feature window and target horizon. This prevents leakage where a window shares raw measurements or target observations with the next partition. Class imbalance is handled through training-only weights on the three learned models, without resampling.

## Compute one feature

For samples x₁ through xₙ, the mean is Σxᵢ/n. Population standard deviation is sqrt(Σ(xᵢ − mean)²/n). RMS is sqrt(Σxᵢ²/n), so larger magnitudes raise it regardless of sign. `summarize` also computes minimum, maximum, median, span, last value, first-to-last change and least-squares slope per minute. For slope, center both timestamps and signal values and divide their dot product by the sum of squared centered timestamps. Subtracting the signal mean is implicit because centered timestamps sum to zero. The digital fraction uses a forward hold from each observation to the next observation or t, while transitions count adjacent changes. The time before the first sample does not receive an invented state.

```python
values = data.loc[t - W:t].to_numpy()
offsets = (data.loc[t - W:t].index - t).total_seconds()
features = summarize(values, offsets)
```

The example assumes coverage has already passed. Only keys from `definitions()` enter the classifiers. Event IDs, timestamps, labels and split names remain in the manifest or tables for reporting.

## Train and evaluate

`experiment.train` creates pipelines that fit preprocessing and model estimators on training only. An imputer stores training column summaries. Standardization rescales logistic regression inputs as (x − training mean) / training standard deviation. Logistic regression converts its weighted sum z using sigmoid 1/(1+exp(−z)). Decision trees split feature ranges into regions. Random forest averages predictions across trees. Histogram gradient boosting bins values and adds small trees to improve the current model iteratively.

The dummy reproduces the training prior. Average precision ranks the candidate models by validation precision-recall behavior. The threshold rule maximizes validation F1 under a 5% FPR cap. Once the model and threshold are frozen, `evaluate` verifies the dataset and feature hashes, applies the frozen artifact, and writes the chronological test predictions and report. Train and evaluate protect existing baseline outputs against overwrite.

`metrics` computes TP, TN, FP and FN. Precision is TP/(TP+FP), recall is TP/(TP+FN), specificity is TN/(TN+FP), and F1 is 2TP/(2TP+FP+FN). Balanced accuracy averages recall and specificity. ROC-AUC measures ranking of positives relative to negatives. Average precision weights precision by increments in recall. If the required denominator or both classes are unavailable, the result may be undefined. `event_metrics` counts distinct documented events and computes warning lead time from the first valid alert. It groups false-positive predictions spaced exactly 15 minutes apart and divides episodes by the sum of eligible prediction intervals in days.

`permutation_importance` shuffles one validation feature at a time and measures the change in AP. A correlated substitute can hide a feature's contribution. Forest impurity importance can favor features with many candidate splits. Logistic coefficients are conditional on standardized inputs. None of these measurements establishes causality.

## Run, inspect and troubleshoot

`download_data.main` checks exact archive members, verifies CRCs and takes SHA-256 hashes. Keep downloads in `data/raw/`. If automatic acquisition fails, get the official ZIP from the UCI dataset page, save it as `data/raw/metropt.zip`, and rerun the script. Keep the source CSV untouched.

`figures.main` creates coverage and event timelines, development signal summaries, class counts and selected held-out error panels. `app.py` uses Streamlit's rerun model. Changing navigation or a timestamp reruns the script, while cached functions reuse sensor data and the generated model. Select a recorded day and eligible timestamp to score a historical window. The Reports page downloads existing local result files.

Run `python -m unittest -v` inside the environment. Fixture tests check rule boundaries and data validation. Run the official experiment first to enable the artifact integration check. If package imports fail, use the project's interpreter and pinned requirements. If a split lacks both classes, inspect the exclusion manifest before any revised evaluation. If results are absent, generate them in the order shown in the README.

For a manual dashboard check, launch Streamlit, open the URL printed by the server (usually http://127.0.0.1:8501), and walk through each sidebar section. Select a test prediction time, compare its score to the predictions CSV, and download a report. Capture a genuine screenshot from the running dashboard after checking that it contains only intended dataset and project information.

## Interview questions

**Why avoid a random split?** Adjacent prediction windows share sensor samples and are often tied to the same failure. Mixing them inflates apparent generalization.

**Why can accuracy be high while the model performs poorly?** Negatives dominate. A model can classify many negatives correctly while missing most positive windows.

**Does one detected failure establish useful early warning?** It shows one warning on this retrospective event. The false-alert burden, precision, and missing warning windows remain important, and evaluation across more events and machines is needed.

## Phase II scientific audit

Run the read-only replay with .\.venv\Scripts\python.exe audit.py. It separates independently triggered flags from the first exclusion reason. See the [scientific audit](SCIENTIFIC_AUDIT.md) for the printed counts and examples.
