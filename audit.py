"""Read-only replay of the frozen eligibility rules with finer reason accounting."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from download_data import sha256
from experiment import metrics
from pipeline import FEATURES, H, RESULTS, STEP, W, annotations, load


def reasons(t, start, end, ns, valid, gaps, events, nominal):
    left = ns.searchsorted((t-W).value)
    right = ns.searchsorted(t.value, side="right")
    future = ns.searchsorted((t+H).value, side="right")
    limit = max(60, 6*nominal)*10**9
    active = any(t-W <= e.end and t >= e.start for e in events)
    recovery = any(t > e.end and t-W <= e.end+H for e in events)
    hits = [e.event for e in events if t < e.start <= t+H]
    return {
        "partition_boundary": t-W < start or t+H >= end,
        "active_failure": active,
        "recovery": recovery,
        "insufficient_samples": right-left < max(2, np.ceil(.8*3600/nominal)),
        "invalid_features": bool((~valid[left:right]).any()),
        "lookback_edge_gap": right > left and
            (ns[left]-(t-W).value > limit or t.value-ns[right-1] > limit),
        "internal_history_gap": right > left and gaps[right-1] != gaps[left],
        "incomplete_negative_horizon": not hits and
            (future == right or (t+H).value-ns[future-1] > limit),
        "internal_negative_horizon_gap": not hits and right > 0 and future > right
            and gaps[future-1] != gaps[right-1],
    }, hits


GROUPS = {
    "active_failure": "failure_or_recovery_history", "recovery": "failure_or_recovery_history",
    "insufficient_samples": "sensor_coverage", "invalid_features": "sensor_coverage",
    "lookback_edge_gap": "history_gap", "internal_history_gap": "history_gap",
    "incomplete_negative_horizon": "uncertain_future", "internal_negative_horizon_gap": "uncertain_future",
}


def main():
    data, quality = load()
    nominal = float(next(iter(quality["interval_counts"])))
    ns = data.index.as_unit("ns").asi8
    valid = np.isfinite(data.to_numpy()).all(axis=1)
    gaps = np.r_[0, np.cumsum(np.diff(ns) > max(60, 6*nominal)*10**9)]
    events = annotations()
    bounds = [data.index.min(), pd.Timestamp("2020-06-01"), pd.Timestamp("2020-07-01"),
              data.index.max()+pd.Timedelta(seconds=1)]
    frozen = pd.read_csv(FEATURES.parent/"manifest.csv", parse_dates=["time"], keep_default_na=False)
    records = []
    for position, split in enumerate(("train", "validation", "test")):
        start, end = bounds[position:position+2]
        for row in frozen.loc[frozen.split.eq(split)].itertuples():
            flags, hits = reasons(row.time,start,end,ns,valid,gaps,events,nominal)
            first = next((name for name, flag in flags.items() if flag), "")
            assert GROUPS.get(first,first) == row.exclusion, row
            if not first:
                assert int(bool(hits)) == float(row.label) and ",".join(hits) == row.event, row
            records.append({"split":split,"time":row.time,"exclusive":first or "eligible",**flags})
    replay = pd.DataFrame(records)
    feature = pd.read_csv(FEATURES, parse_dates=["time"])
    pd.testing.assert_frame_equal(
        replay.loc[replay.exclusive.eq("eligible"),["split","time"]].reset_index(drop=True),
        feature[["split","time"]].reset_index(drop=True))
    test = feature.query("split == 'test'")
    warning = test.query("label == 1")
    assert len(warning)==64 and warning.event.eq("E04").all()
    pred = pd.read_csv(RESULTS/"predictions.csv",parse_dates=["time"])
    false = pred.loc[pred.alert & pred.label.eq(0)]
    assert false.time.diff().ne(STEP).sum()==41
    print("Exclusive")
    print(pd.crosstab(replay.exclusive,replay.split).to_string())
    print("Overlapping")
    print(replay.drop(columns=["time","exclusive"]).groupby("split").sum().T.to_string())
    print("Monitoring equivalent days", (feature.groupby("split").size()/96).to_dict())
    print("E04 range", warning.time.min(),warning.time.max())
    print("Majority",json.dumps(metrics(test.label,np.zeros(len(test)),.5)))
    print("Correlation pairs >= .95", int(np.triu(feature.query("split == 'train'").iloc[:,5:].corr().abs().ge(.95),1).sum()))
    print("Frozen evaluation SHA-256",sha256(RESULTS/"evaluation.json"))


if __name__ == "__main__":
    main()
