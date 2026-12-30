"""Compare 139 and 140 under three refits per prediction and a common test set."""
import argparse
from pathlib import Path

from research.concentrate139 import run
import numpy as np
import pandas as pd

OUT = Path("results/140")
METRICS = ["fraction90","top3","mask_win"]
LIBS = run.match.LIBS


def compare(ours,controls):
    keys = ["task","model","eligible","n","n_test","groups","features","logloss",*METRICS]
    data = pd.concat([ours[keys],controls[keys]],ignore_index=True)
    models = list(run.ARMS)+list(LIBS)
    if (len(data)!=100 or set(data.model)!=set(models) or data.task.nunique()!=20
            or data.duplicated(["task","model"]).any() or not data.eligible.all()
            or (data.groupby("task")[keys[3:7]].nunique()!=1).any().any()
            or not np.isfinite(data[keys[3:]].to_numpy()).all()):
        raise ValueError("Unpaired task comparison")
    # Restore the count grids before comparing ties in rounded CSV files.
    for field,scale in zip(METRICS,(2*data.n*data.groups,3*data.n,256*data.n),strict=True):
        restored = (data[field]*scale).round()/scale
        if not (abs(restored-data[field])<1e-10).all():
            raise ValueError("Off-grid metric")
        data[field] = restored
    logloss = data.pivot(index="task",columns="model",values="logloss")
    effects,quality = [],[]
    for name in run.ARMS:
        other = next(k for k in run.ARMS if k!=name)
        temp = data.replace({"model":{name:"tail",other:"compact_six"}})
        rows = run.match.bounds(temp)
        rows["competitor"] = rows.competitor.replace({"compact_six":other})
        effects.append(rows.assign(model=name))
        for lib in (*LIBS,other):
            level = 1-.05/3 if lib in LIBS else .95
            quality.append(dict(model=name,reference=lib,
                                **run.bench.previous.paired(logloss[name],logloss[lib],level)))
    means = data.groupby("model",as_index=False)[["logloss",*METRICS]].mean().sort_values("logloss")
    return dict(predictive=pd.DataFrame(quality),effects=pd.concat(effects,ignore_index=True),combined=means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    args = parser.parse_args()
    tables = compare(pd.read_csv(run.OUT/"tasks.csv"),pd.read_csv(OUT/"tasks.csv"))
    for name,df in tables.items():
        path = OUT/(name+".csv")
        blob = df.to_csv(index=False,float_format="%.12g",lineterminator="\n").encode()
        if args.build:
            with path.open("xb") as file:
                file.write(blob)
        elif blob!=path.read_bytes():
            raise ValueError("Changed "+str(path))
    print(tables["combined"].round(6).to_string(index=False))
    scores = tables["effects"]
    print(scores.groupby(["model","family"]).pass_3pp.sum())


if __name__=="__main__":
    main()
