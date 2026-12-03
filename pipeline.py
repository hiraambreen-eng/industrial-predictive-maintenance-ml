"""Audit official sensor data and build purged chronological feature windows."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from download_data import CSV

ANALOG = "TP2 TP3 H1 DV_pressure Reservoirs Oil_temperature Motor_current".split()
DIGITAL = "COMP DV_eletric Towers MPG LPS Pressure_switch Oil_level Caudal_impulses".split()
SIGNALS = ANALOG + DIGITAL
W = pd.Timedelta(hours=1)
H = pd.Timedelta(days=1)
STEP = pd.Timedelta(minutes=15)
RESULTS = Path("results")
FEATURES = Path("data/processed/features.csv")


def load(path=CSV):
    raw = pd.read_csv(path)
    missing = set(["timestamp", *SIGNALS]) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    stamp = pd.to_datetime(raw.timestamp, format="%Y-%m-%d %H:%M:%S", errors="raise")
    if stamp.isna().any():
        raise ValueError("Missing timestamps")
    data = raw[SIGNALS].apply(pd.to_numeric, errors="raise")
    data.index = pd.DatetimeIndex(stamp, name="timestamp")
    duplicates = data.index.duplicated(keep=False)
    conflicts = data.loc[duplicates].groupby(level=0).nunique(dropna=False).gt(1).any(axis=1)
    infinite = np.isinf(data).sum()
    audit = {"shape": list(raw.shape), "columns": raw.columns.tolist(), "types": raw.dtypes.astype(str).to_dict(),
             "missing": raw.isna().sum().to_dict(), "infinite": infinite.to_dict(),
             "exact_raw_duplicates": int(raw.duplicated().sum()),
             "duplicate_sensor_rows": int(data.reset_index().duplicated().sum()),
             "duplicate_timestamp_rows": int(duplicates.sum()), "conflicting_timestamps": int(conflicts.sum()),
             "out_of_order": int((stamp.diff().dt.total_seconds() < 0).sum()),
             "delimiters": {"timestamp_format": "%Y-%m-%d %H:%M:%S"}}
    data = data.loc[~data.index.isin(conflicts[conflicts].index)]
    data = data.loc[~data.index.duplicated()].sort_index().replace([np.inf, -np.inf], np.nan)
    delta = data.index.to_series().diff().dt.total_seconds().dropna()
    audit.update(start=str(data.index.min()), end=str(data.index.max()),
                 interval_counts={str(k): int(v) for k, v in delta.value_counts().head(20).items()},
                 gap_over_60_seconds=int((delta > 60).sum()), largest_gap_seconds=float(delta.max()),
                 analog_ranges={s: [float(data[s].min()), float(data[s].max())] for s in ANALOG},
                 digital_values={s: {str(k): int(v) for k, v in data[s].value_counts(dropna=False).items()} for s in DIGITAL})
    for name in DIGITAL:
        if not data[name].dropna().isin([0, 1]).all():
            raise ValueError(f"Unexpected digital state in {name}")
    return data, audit


def annotations():
    events = pd.read_csv("events.csv", parse_dates=["start", "end"])
    if events.event.duplicated().any() or (events.end < events.start).any():
        raise ValueError("Invalid official event annotations")
    return list(events.itertuples(index=False))


def classify(t, events):
    for event in events:
        if t - W <= event.end + H and t >= event.start:
            return None, ""
    hits = [event.event for event in events if t < event.start <= t + H]
    return int(bool(hits)), ",".join(hits)


def definitions():
    analog = {"mean": "arithmetic mean", "std": "population standard deviation", "min": "minimum",
              "max": "maximum", "median": "median", "rms": "square root of mean squared values",
              "range": "maximum minus minimum", "last": "final sample", "change": "last minus first",
              "slope": "ordinary least-squares slope per minute"}
    digital = {"fraction": "time-weighted active fraction under forward hold to prediction time",
               "transitions": "number of adjacent state changes", "last": "final state"}
    return {f"{sensor}__{stat}": {"sensor": sensor, "definition": desc,
                                  "unit": "state-derived" if sensor in DIGITAL else
                                  ("A" if sensor == "Motor_current" else "°C" if sensor == "Oil_temperature" else "bar"),
                                  "interpretation": "Window summary of the measured sensor"}
            for sensor in SIGNALS for stat, desc in (digital if sensor in DIGITAL else analog).items()}


def summarize(values, seconds):
    seconds = np.asarray(seconds, dtype=float)
    analog = np.column_stack((values[:, :7], values[:, 4] - values[:, 1]))
    centered = (seconds - seconds.mean()) / 60
    stats = np.stack([analog.mean(0), analog.std(0), analog.min(0), analog.max(0),
                      np.median(analog, axis=0), np.sqrt(np.mean(analog**2, axis=0)),
                      np.ptp(analog, axis=0), analog[-1], analog[-1] - analog[0],
                      centered @ analog / (centered @ centered)], axis=1)
    states = values[:, 7:]
    weights = np.diff(seconds, append=0)
    digital = np.stack([weights @ states / weights.sum(), (np.diff(states, axis=0) != 0).sum(0),
                        states[-1]], axis=1)
    features = np.concatenate([stats[:7].ravel(), digital.ravel()])
    return dict(zip(definitions(), features, strict=True))


def build(data, events, nominal):
    ns = data.index.as_unit("ns").asi8
    values = data.to_numpy(dtype=float)
    gap_limit = max(60, 6 * nominal) * 1e9
    large = np.r_[0, np.cumsum(np.diff(ns) > gap_limit)]
    splits = [("train", data.index.min(), pd.Timestamp("2020-06-01")),
              ("validation", pd.Timestamp("2020-06-01"), pd.Timestamp("2020-07-01")),
              ("test", pd.Timestamp("2020-07-01"), data.index.max() + pd.Timedelta(seconds=1))]
    rows, manifest = [], []
    for split, start, end in splits:
        for t in pd.date_range(start.ceil(STEP), min(end, data.index.max()), freq=STEP, inclusive="left"):
            label, event = classify(t, events)
            reason = ""
            a, b, c = ns.searchsorted([(t-W).value, t.value, (t+H).value], side="left")
            b = ns.searchsorted(t.value, side="right")
            c = ns.searchsorted((t+H).value, side="right")
            if t-W < start or t+H >= end:
                reason = "partition_boundary"
            elif label is None:
                reason = "failure_or_recovery_history"
            elif b-a < max(2, np.ceil(.8*3600/nominal)) or not np.isfinite(values[a:b]).all():
                reason = "sensor_coverage"
            elif (ns[a]-(t-W).value > gap_limit or t.value-ns[b-1] > gap_limit
                  or large[b-1] != large[a]):
                reason = "history_gap"
            elif label == 0 and (c == b or (t+H).value-ns[c-1] > gap_limit or large[c-1] != large[b-1]):
                reason = "uncertain_future"
            item = {"time": t, "split": split, "label": label, "event": event, "exclusion": reason}
            manifest.append(item)
            if not reason:
                rows.append({**item, **summarize(values[a:b], (ns[a:b]-t.value)/1e9)})
    return pd.DataFrame(rows), pd.DataFrame(manifest)


def main():
    data, audit = load()
    events = annotations()
    audit["events"] = {e.event: {"during": len(data.loc[e.start:e.end]),
                      "before_24h": len(data.loc[e.start-H:e.start]),
                      "after_24h": len(data.loc[e.end:e.end+H])} for e in events}
    nominal = float(next(iter(audit["interval_counts"])))
    RESULTS.mkdir(exist_ok=True)
    FEATURES.parent.mkdir(parents=True, exist_ok=True)
    (RESULTS/"data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    features, manifest = build(data, events, nominal)
    manifest.to_csv(FEATURES.parent/"manifest.csv", index=False)
    features.to_csv(FEATURES, index=False)
    (RESULTS/"features.json").write_text(json.dumps(definitions(), indent=2), encoding="utf-8")
    print(features.groupby(["split","label"]).size())
    print(manifest.groupby(["split","exclusion"]).size())


if __name__ == "__main__":
    main()
