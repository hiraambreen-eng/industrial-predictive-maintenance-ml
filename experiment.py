"""Select on validation, freeze the artifact, then evaluate the held-out test."""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from download_data import CSV, sha256
from pipeline import FEATURES, RESULTS, STEP, annotations, definitions

SEED = 42
ARTIFACT = Path("models/frozen.joblib")
FPR_LIMIT = .05


def metrics(y, score, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(y, score >= threshold, labels=[0, 1]).ravel())
    def ratio(a, b):
        return a / b if b else None
    recall, specificity = ratio(tp, tp+fn), ratio(tn, tn+fp)
    both = len(set(y)) == 2
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=ratio(tp+tn,tp+tn+fp+fn),
                precision=ratio(tp,tp+fp), recall=recall, specificity=specificity,
                balanced_accuracy=(recall+specificity)/2 if both else None,
                f1=ratio(2*tp,2*tp+fp+fn), fpr=ratio(fp,fp+tn), fnr=ratio(fn,fn+tp),
                ap=average_precision_score(y,score) if both else None,
                roc_auc=roc_auc_score(y,score) if both else None)


def threshold_for(y, score):
    fpr, tpr, points = roc_curve(y, score, drop_intermediate=False)
    positives = np.count_nonzero(y)
    negatives = len(y)-positives
    f1 = 2*tpr*positives/(positives+tpr*positives+fpr*negatives)
    valid = np.flatnonzero(np.isfinite(points) & (fpr <= FPR_LIMIT))
    if not len(valid):
        return None
    best = max(valid, key=lambda i: (f1[i], -fpr[i], points[i]))
    return float(points[best])


def partitions():
    data = pd.read_csv(FEATURES, parse_dates=["time"])
    parts = {name: data.loc[data.split.eq(name)].copy() for name in ("train","validation","test")}
    for name, part in parts.items():
        if set(part.label) != {0, 1}:
            raise ValueError(f"{name} needs both classes under the predefined protocol")
    return parts


def train():
    if ARTIFACT.exists():
        raise FileExistsError("A frozen baseline already exists. Preserve it before any rerun.")
    parts = partitions()
    train, val = (parts[k] for k in ("train","validation"))
    cols = list(definitions())
    models = {
        "Dummy": make_pipeline(SimpleImputer(), DummyClassifier(strategy="prior")),
        "Logistic regression": make_pipeline(SimpleImputer(), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=500, random_state=SEED)),
        "Random forest": make_pipeline(SimpleImputer(),
            RandomForestClassifier(n_estimators=100,max_depth=8,min_samples_leaf=5,
                                   class_weight="balanced",random_state=SEED,n_jobs=2)),
        "Histogram gradient boosting": make_pipeline(SimpleImputer(),
            HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,random_state=SEED)),
    }
    comparison, thresholds = {}, {}
    for name, model in models.items():
        settings = {}
        if name == "Histogram gradient boosting":
            settings["histgradientboostingclassifier__sample_weight"] = compute_sample_weight("balanced",train.label)
        start = perf_counter()
        model.fit(train[cols],train.label,**settings)
        elapsed = perf_counter()-start
        start = perf_counter()
        scores = model.predict_proba(val[cols])[:,1]
        inference = perf_counter()-start
        threshold = thresholds[name] = threshold_for(val.label.to_numpy(), scores)
        comparison[name] = {"seconds":elapsed,"inference_seconds":inference,
                            "model_bytes":len(__import__("pickle").dumps(model)),
                            "parameters":model.steps[-1][1].get_params(),
                            "default":metrics(val.label,scores,.5),
                            "operating":metrics(val.label,scores,threshold) if threshold is not None else None}
    winner = max(comparison,key=lambda name: (comparison[name]["default"]["ap"],
                 comparison[name]["default"]["f1"] or 0))
    threshold = thresholds[winner]
    if threshold is None:
        print("No finite observed score threshold met the validation FPR cap. Default 0.5 only.")
    model = models[winner]
    artifact = {"model":model,"name":winner,"threshold":threshold,"features":cols,
                "data_sha256":sha256(CSV),"features_sha256":sha256(FEATURES),"seed":SEED,
                "python":platform.python_version(),
                "versions":{p:version(p) for p in ("numpy","pandas","scikit-learn","joblib")},
                "validation":comparison}
    ARTIFACT.parent.mkdir(exist_ok=True)
    joblib.dump(artifact,ARTIFACT)
    np.testing.assert_allclose(model.predict_proba(val[cols]),
        joblib.load(ARTIFACT)["model"].predict_proba(val[cols]),atol=1e-12,rtol=0)
    importance = permutation_importance(model,val[cols],val.label,scoring="average_precision",
                                        n_repeats=3,random_state=SEED)
    table = pd.DataFrame({"feature":cols,"permutation_ap":importance.importances_mean,
                          "logistic_coefficient":models["Logistic regression"].steps[-1][1].coef_[0],
                          "forest_impurity":models["Random forest"].steps[-1][1].feature_importances_})
    table.sort_values("permutation_ap",ascending=False).to_csv(RESULTS/"importance.csv",index=False)
    print(winner,threshold,ARTIFACT.stat().st_size)
    print({name:round(record["default"]["ap"],5) for name,record in comparison.items()})


def event_metrics(test):
    entries = []
    for e in annotations():
        matches = test[test.event.fillna("").str.split(",").map(lambda ids: e.event in ids)]
        if len(matches):
            detected = matches[matches.alert]
            earliest = detected.time.min()
            entries.append({"event":e.event,"eligible_windows":len(matches),"detected":bool(len(detected)),
                            "first_alert":str(earliest) if len(detected) else None,
                            "lead_hours":(e.start-earliest).total_seconds()/3600 if len(detected) else None})
    false = test[test.alert & test.label.eq(0)]
    episodes = int(false.time.diff().ne(STEP).sum())
    days = len(test)*STEP.total_seconds()/86400
    return entries, episodes, episodes/days


def evaluate():
    target = RESULTS/"evaluation.json"
    if target.exists():
        raise FileExistsError("Preserve the original held-out report before rerunning.")
    artifact = joblib.load(ARTIFACT)  # Trusted local output only.
    if sha256(FEATURES) != artifact["features_sha256"] or sha256(CSV) != artifact["data_sha256"]:
        raise ValueError("Artifact inputs differ from frozen hashes")
    parts = partitions()
    test = parts["test"].copy()
    start = perf_counter()
    test["score"] = artifact["model"].predict_proba(test[artifact["features"]])[:,1]
    inference = perf_counter()-start
    threshold = artifact["threshold"]
    effective = .5 if threshold is None else threshold
    test["alert"] = test.score >= effective
    events, episodes, rate = event_metrics(test)
    precision, recall, _ = precision_recall_curve(test.label,test.score)
    fpr, tpr, _ = roc_curve(test.label,test.score)
    test[["time","label","event","score","alert"]].to_csv(RESULTS/"predictions.csv",index=False)
    pd.DataFrame(events).to_csv(RESULTS/"event_evaluation.csv",index=False)
    report = {k:v for k,v in artifact.items() if k!="model"}
    report.update(default=metrics(test.label,test.score,.5),
                  operating=metrics(test.label,test.score,threshold) if threshold is not None else None,
                  events=events,false_episodes=episodes,episodes_per_monitoring_day=rate,
                  inference_seconds=inference,artifact_bytes=ARTIFACT.stat().st_size,
                  partitions={k:{"negative":int(v.label.eq(0).sum()),"positive":int(v.label.eq(1).sum()),
                                "events":sorted(set(",".join(v.event.dropna()).split(","))-{""}),
                                "first":str(v.time.min()),"last":str(v.time.max())} for k,v in parts.items()},
                  curves={"precision":precision.tolist(),"recall":recall.tolist(),
                          "fpr":fpr.tolist(),"tpr":tpr.tolist()})
    target.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print({k:report[k] for k in ("partitions","default","operating","events","false_episodes","episodes_per_monitoring_day")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["train","evaluate"])
    with threadpool_limits(limits=2):
        {"train":train,"evaluate":evaluate}[parser.parse_args().stage]()
