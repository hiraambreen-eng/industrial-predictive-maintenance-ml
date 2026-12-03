"""Create development-only EDA and descriptive frozen test diagnostics."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pipeline import ANALOG, DIGITAL, FEATURES, RESULTS, annotations, load


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", dpi=160)
    plt.close(fig)


def main():
    data, _ = load()
    dev = data.loc[data.index < pd.Timestamp("2020-07-01")]
    folder = RESULTS/"eda"
    fig, ax = plt.subplots()
    data.iloc[:,0].resample("D").size().plot(ax=ax, title="Daily timestamp coverage (all partitions)")
    save(fig,folder,"coverage")
    axes = dev[ANALOG].hist(bins=35, figsize=(12,8))
    save(axes.ravel()[0].figure,folder,"analog_distributions")
    for name, columns in {"current":["Motor_current"],"pressure":ANALOG[:5],
                           "temperature":["Oil_temperature"],"digital":DIGITAL}.items():
        axes = dev[columns].resample("30min").mean().plot(subplots=True, figsize=(10, max(3,1.5*len(columns))))
        save(axes[0].figure,folder,name)
    fig,ax=plt.subplots()
    chart=ax.imshow(dev[ANALOG].corr(),vmin=-1,vmax=1,cmap="coolwarm")
    ax.set_xticks(range(len(ANALOG)),ANALOG,rotation=45,ha="right")
    ax.set_yticks(range(len(ANALOG)),ANALOG)
    fig.colorbar(chart,ax=ax)
    save(fig,folder,"correlation")
    fig,ax=plt.subplots()
    for e in annotations():
        ax.plot([e.start,e.end],[e.event,e.event],linewidth=5)
    save(fig,folder,"events")
    features=pd.read_csv(FEATURES)
    ax=features.groupby(["split","label"]).size().unstack().plot.bar(logy=True)
    save(ax.figure,folder,"labels")
    predictions=pd.read_csv(RESULTS/"predictions.csv",parse_dates=["time"])
    for name, mask in {"false_positive":predictions.alert & predictions.label.eq(0),
                       "false_negative":~predictions.alert & predictions.label.eq(1),
                       "documented_warning":predictions.label.eq(1)}.items():
        if mask.any():
            at=predictions.loc[mask,"time"].iloc[0]
            window=data.loc[at-pd.Timedelta(hours=1):at]
            axes=window[["Motor_current","TP3","Oil_temperature"]].plot(subplots=True, title=str(at))
            save(axes[0].figure,RESULTS/"diagnostics",name)


if __name__=="__main__":
    main()
