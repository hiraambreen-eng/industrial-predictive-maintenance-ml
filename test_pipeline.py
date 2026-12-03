"""Small deterministic fixtures plus optional checks against generated artifacts."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiment import ARTIFACT, event_metrics, metrics, threshold_for
from audit import reasons
from pipeline import FEATURES, H, RESULTS, SIGNALS, W, build, classify, definitions, load, summarize


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.start = pd.Timestamp("2020-04-18")
        self.event = SimpleNamespace(event="QA", start=self.start, end=self.start+pd.Timedelta(hours=2))

    def test_exact_horizon(self):
        self.assertEqual(classify(self.start-H,[self.event]),(1,"QA"))
        self.assertEqual(classify(self.start-H-pd.Timedelta(seconds=1),[self.event]),(0,""))

    def test_active_and_recovery_history(self):
        for time in (self.start,self.event.end+H,self.event.end+H+W):
            self.assertEqual(classify(time,[self.event]),(None,""))
        self.assertEqual(classify(self.event.end+H+W+pd.Timedelta(seconds=1),[self.event]),(0,""))

    def test_features(self):
        values=np.zeros((3,15))
        values[:,0]=[1,2,3]
        values[:,7]=[0,1,0]
        result=summarize(values,[-120,-60,0])
        self.assertEqual(result["TP2__slope"],1)
        self.assertEqual(result["TP2__mean"],2)
        self.assertAlmostEqual(result["TP2__rms"],np.sqrt(14/3))
        self.assertEqual(result["COMP__fraction"],.5)
        self.assertEqual(result["COMP__transitions"],2)
        self.assertEqual(len(result),94)
        self.assertEqual(result,summarize(values,[-120,-60,0]))

    def test_temporal_purge_and_no_future_feature(self):
        index=pd.date_range("2020-05-30","2020-06-03",freq="1min")
        data=pd.DataFrame(0.,index=index,columns=SIGNALS)
        features,manifest=build(data,[],60)
        before=features[features.split.eq("train")]
        after=features[features.split.eq("validation")]
        self.assertLess(before.time.max()+H,after.time.min()-W)
        self.assertIn("partition_boundary",manifest.exclusion.tolist())
        t=after.time.iloc[0]
        data.loc[data.index>t,"TP2"]=100
        modified,_=build(data,[],60)
        self.assertEqual(modified.loc[modified.time.eq(t),"TP2__max"].item(),0)
        self.assertEqual(set(features)-set(definitions()),{"time","split","label","event","exclusion"})

    def test_missing_feature_coverage(self):
        idx=pd.date_range("2020-06-01","2020-06-04",freq="1min")
        data=pd.DataFrame(0.,index=idx,columns=SIGNALS)
        data.iloc[:120,0]=np.nan
        _,manifest=build(data,[],60)
        self.assertIn("sensor_coverage",manifest.exclusion.tolist())

    def test_schema_duplicates_and_order(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
            path=Path(d)/"small.csv"
            rows=pd.DataFrame(0.,index=range(4),columns=SIGNALS)
            rows["timestamp"]=["2020-02-01 00:00:10","2020-02-01 00:00:00",
                               "2020-02-01 00:00:10","2020-02-01 00:00:20"]
            rows.to_csv(path,index=False)
            data,audit=load(path)
            self.assertEqual(len(data),3)
            self.assertEqual(audit["out_of_order"],1)
            self.assertEqual(audit["duplicate_timestamp_rows"],2)
            rows.loc[2,"TP2"]=1
            rows.to_csv(path,index=False)
            self.assertEqual(load(path)[1]["conflicting_timestamps"],1)
            rows.drop(columns=["TP2"]).to_csv(path,index=False)
            with self.assertRaises(ValueError):
                load(path)

    def test_invalid_timestamp(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
            path=Path(d)/"small.csv"
            pd.DataFrame([{**dict.fromkeys(SIGNALS,0),"timestamp":"invalid"}]).to_csv(path,index=False)
            with self.assertRaises(ValueError):
                load(path)

    def test_metrics_and_threshold(self):
        y=np.array([0,0,1,1])
        scores=np.array([.1,.4,.3,.8])
        self.assertEqual(threshold_for(y,scores),.8)
        result=metrics(y,scores,.35)
        self.assertEqual([result[k] for k in ("tn","fp","fn","tp")],[1,1,1,1])
        self.assertEqual(result["f1"],.5)
        self.assertIsNone(metrics([0,0],np.array([.1,.2]),.5)["roc_auc"])

    def test_gap_and_incomplete_horizon_accounting(self):
        t = pd.Timestamp("2020-06-02")
        index = pd.date_range(t-W, t+H, freq="10s")
        index = index[(index < t-pd.Timedelta(minutes=30)) |
                      (index > t-pd.Timedelta(minutes=28))]
        index = index[index <= t+H-pd.Timedelta(minutes=2)]
        ns = index.as_unit("ns").asi8
        gaps = np.r_[0, np.cumsum(np.diff(ns) > 60*10**9)]
        flags, hits = reasons(t,t-W,t+2*H,ns,np.ones(len(ns),dtype=bool),gaps,[],10)
        self.assertFalse(hits)
        self.assertFalse(flags["insufficient_samples"])
        self.assertTrue(flags["internal_history_gap"])
        self.assertTrue(flags["incomplete_negative_horizon"])
        self.assertFalse(flags["partition_boundary"])

    def test_frozen_majority_comparison(self):
        y = np.r_[np.zeros(655), np.ones(64)]
        result = metrics(y, np.zeros(len(y)), .5)
        self.assertEqual((result["tn"],result["fn"]),(655,64))
        self.assertEqual(result["balanced_accuracy"],.5)
        self.assertEqual(result["recall"],0)
        self.assertIsNone(result["precision"])

    def test_event_episodes(self):
        table=pd.DataFrame({"time":pd.to_datetime(["2020-07-15 12:00","2020-07-15 12:15",
               "2020-07-15 13:00","2020-07-15 14:00"],format="mixed"),
               "event":["","","","E04"],"label":[0,0,0,1],"alert":[True]*4})
        events,count,_=event_metrics(table)
        self.assertEqual(count,2)
        self.assertEqual(events[0]["lead_hours"],.5)

    @unittest.skipUnless(ARTIFACT.exists() and (RESULTS/"predictions.csv").exists(), "Run the official experiment first")
    def test_frozen_artifact_reproduces_export(self):
        import joblib
        model=joblib.load(ARTIFACT)
        rows=pd.read_csv(FEATURES).query("split == 'test'")
        stored=pd.read_csv(RESULTS/"predictions.csv")
        scores=model["model"].predict_proba(rows[model["features"]])[:,1]
        np.testing.assert_allclose(scores,stored.score,rtol=0,atol=1e-12)


if __name__=="__main__":
    unittest.main()
