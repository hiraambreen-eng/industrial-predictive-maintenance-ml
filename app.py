"""Retrospective MetroPT-3 monitoring dashboard."""
import json

import joblib
import pandas as pd
import streamlit as st

from experiment import ARTIFACT
from pipeline import DIGITAL, FEATURES, RESULTS, W, load

st.set_page_config(page_title="MetroPT-3 Compressor Monitoring", layout="wide")
PAGES = ["Overview", "Sensor monitoring", "Failure risk", "Model evaluation", "Diagnostics", "Reports"]
page = st.sidebar.radio("Research workspace", PAGES)
st.title(page)
st.caption("MetroPT-3 • Railway air production unit • Historical research prototype")
if not (RESULTS/"evaluation.json").is_file():
    st.info("Run download_data.py, pipeline.py, experiment.py train, then experiment.py evaluate.")
    st.stop()
report=json.loads((RESULTS/"evaluation.json").read_text(encoding="utf-8"))


def held_out_caution():
    operating = report["operating"] or report["default"]
    event_count = len(report["events"])
    st.warning(
        f"Poor held-out generalization. Positive-window recall was {operating['recall']:.2%}, "
        f"with {report['false_episodes']} false-alert episodes and "
        f"{report['episodes_per_monitoring_day']:.2f} per equivalent monitoring day. "
        f"The test included {event_count} independent documented failure event. "
        "Risk scores are advisory and uncalibrated."
    )


@st.cache_data
def feature_rows():
    return pd.read_csv(FEATURES,parse_dates=["time"])


@st.cache_data
def sensors():
    return load()[0]


@st.cache_resource
def artifact():
    return joblib.load(ARTIFACT)  # Fixed local path. Never accept serialized uploads.


def latest_window(at):
    data=sensors().loc[at-W:at]
    if data.empty:
        st.warning("There are no sensor records in this window.")
        return
    st.line_chart(data[["TP2","TP3","Reservoirs"]])
    st.line_chart(data[["Motor_current"]])
    st.line_chart(data[["Oil_temperature"]])
    st.line_chart(data[DIGITAL])
    gaps=data.index.to_series().diff().dt.total_seconds()
    st.metric("Largest internal gap (seconds)",gaps.max())


if page=="Overview":
    held_out_caution()
    st.write("The UCI MetroPT-3 dataset records compressor sensor measurements from a railway air production unit. "
             "The model estimates risk of a documented failure onset within the next 24 hours.")
    cols=st.columns(3)
    cols[0].metric("Selected model",report["name"])
    cols[1].metric("Prediction horizon","24 hours")
    cols[2].metric("Held-out average precision",f'{report["default"]["ap"]:.3f}')
    st.metric("Validation average precision",f'{report["validation"][report["name"]]["default"]["ap"]:.3f}')
    st.warning("Retrospective research only. Risk scores are advisory and are not validated failure probabilities or safety instructions.")
elif page in ("Sensor monitoring","Failure risk"):
    features=feature_rows()
    split=st.selectbox("Chronological partition",["train","validation","test"])
    subset=features.loc[features.split.eq(split)].set_index("time")
    day=st.selectbox("Recorded day",list(subset.index.normalize().unique()),format_func=lambda t:str(t.date()))
    at=st.selectbox("Eligible historical prediction time",list(subset.loc[str(day.date())].index))
    if page=="Failure risk":
        if not ARTIFACT.is_file():
            st.info("Run experiment.py train to generate the trusted local artifact.")
            st.stop()
        fitted=artifact()
        score=float(fitted["model"].predict_proba(subset.loc[[at],fitted["features"]])[0,1])
        threshold=.5 if fitted["threshold"] is None else fitted["threshold"]
        st.metric("Risk score",f"{score:.5f}")
        st.write(f"{'Warning' if score >= threshold else 'Below alert threshold'} for the next 24 hours (threshold {threshold:.5f}).")
        st.caption("Advisory historical assessment. Do not use for safety decisions.")
    latest_window(at)
elif page=="Model evaluation":
    held_out_caution()
    st.subheader("Validation model comparison")
    st.dataframe(pd.DataFrame({k:v["default"] for k,v in report["validation"].items()}).T)
    st.subheader("Frozen held-out evaluation")
    for name in ("default","operating"):
        if report[name] is not None:
            st.write(name.title(),pd.DataFrame([report[name]]))
    curves=report["curves"]
    st.line_chart(pd.DataFrame({"recall":curves["recall"],"precision":curves["precision"]}),x="recall",y="precision")
    st.line_chart(pd.DataFrame({"FPR":curves["fpr"],"TPR":curves["tpr"]}),x="FPR",y="TPR")
    st.dataframe(pd.DataFrame(report["partitions"]).T)
    st.dataframe(pd.DataFrame(report["events"]))
    st.metric("False-alert episodes",report["false_episodes"])
elif page=="Diagnostics":
    st.caption("Validation permutation importance measures score sensitivity. It does not establish causality.")
    st.dataframe(pd.read_csv(RESULTS/"importance.csv").head(20))
    for figure in sorted((RESULTS/"diagnostics").glob("*.png")):
        st.image(str(figure),caption=figure.stem.replace("_"," ").title())
    st.write("A single compressor and one held-out documented event limit generalization. Unreported failures may appear as negatives.")
else:
    for name in ("predictions.csv","event_evaluation.csv","evaluation.json","importance.csv"):
        path=RESULTS/name
        st.download_button(f"Download {name}",path.read_bytes(),file_name=name)
    st.download_button("Download feature definitions",(RESULTS/"features.json").read_bytes(),file_name="features.json")
