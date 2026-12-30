"""Factor the effects of geometry, opening pair and path weighting on panel 131."""
from functools import lru_cache
import gzip
import json
from pathlib import Path

from research.holdout131 import bench
from research.blend128 import run as selection
from boostpaths.adaptive_table import AdaptiveTableBoost
import numpy as np
import pandas as pd

OUT = Path("results/136")
source = selection.source
ARMS = {m+"_"+w:dict(mode=m,pairs=n) for m in ("single","axis","adaptive")
        for w,n in (("paired",16),("plain",0))}
CONTRASTS = dict(geometry={"single_paired":1,"axis_paired":-1},
                 weights={"single_paired":1,"single_plain":-1},
                 pair={"adaptive_paired":1,"single_paired":-1},
                 interaction={"single_paired":1,"axis_paired":-1,"single_plain":-1,"axis_plain":1})


def signature():
    return dict(models={k:AdaptiveTableBoost(**params).get_params() for k,params in ARMS.items()},
                contrasts=CONTRASTS,source=bench.locked(False)[1],files={p:source.hash_file(p) for p in
                    ("research/factor136/run.py","research/factor136/plan.md","research/blend128/run.py")})


@lru_cache(maxsize=1)
def control():
    with gzip.open(bench.ROOT/"runs.jsonl.gz","rt") as file:
        return {(r["task"],r["seed"]):r for r in map(json.loads,file) if r["model"]=="adaptive"}


def jobs():
    panel = bench.locked(False)[0]
    return [(t,s) for t in sorted(panel["tasks"],key=lambda t:-panel["rows"][t]) for s in bench.SEEDS]


def fit(job):
    t,s = job
    ref = control()[job]
    meta,data,_ = bench.prepare(t,s,bool(ref["categorical"]))
    if any(v!=ref[k] for k,v in meta.items()):
        raise ValueError("Unexpected data")
    x,y,test,yt,tr,val,groups,_ = data
    models = {k:AdaptiveTableBoost(random_state=s,**params) for k,params in ARMS.items()}
    fits = []
    for name,m in selection.shared(models,x,y,tr,val):
        raw = m.decision_function(test)
        trees = m.estimators_[2].estimators_
        item = dict(model=name,raw_hash=bench.digest(raw),**bench.previous.metrics(raw,yt),
                    rounds=m.rounds_.tolist(),weights=m.weights_.tolist(),weight3=float(m.weights_[2]),
                    curves_hash=bench.digest(*m.validation_curves_),
                    conditional_hash=bench.conditional_hash(m.conditional_,m.rounds_),
                    multi=sum(int((tree.kind>1).sum()) for tree in trees),
                    continued=sum(int((tree.kind[:-1]>1).sum()) for tree in trees),
                    pair=int(sum(tree.paired for tree in trees)))
        fits.append(item)
    return dict(task=t,seed=s,fits=fits,**{k:meta[k] for k in bench.IDENTITY})


def effects(scores):
    out = []
    for name,coefs in CONTRASTS.items():
        d = sum(scores[k]*v for k,v in coefs.items())
        low,high = bench.previous.interval(d,1-.05/4)
        loo = (d.sum()-d)/(len(d)-1)
        out.append(dict(contrast=name,delta=d.mean(),low=low,high=high,median=d.median(),
                        loo_min=loo.min(),loo_max=loo.max(),wins=int((d<-1e-12).sum()),
                        losses=int((d>1e-12).sum()),best=d.idxmin(),worst=d.idxmax()))
    return pd.DataFrame(out)


def tables(data):
    if [(r["task"],r["seed"]) for r in data]!=jobs() or set(jobs())!=set(control()):
        raise ValueError("Coverage")
    rows = []
    for row in data:
        ref = control()[row["task"],row["seed"]]
        if (any(row[k]!=ref[k] for k in bench.IDENTITY) or
                [r["model"] for r in row["fits"]]!=list(ARMS)):
            raise ValueError("Wrong pairing")
        for r in row["fits"]:
            if (r["model"]=="single_paired" and any(r[k]!=ref[k] for k in
                ("raw_hash","rounds","weights","curves_hash","pred_hash","conditional_hash"))):
                raise ValueError("Wrong primary control")
            if (not 0<=r["continued"]<=r["multi"] or (r["model"].startswith("axis") and r["multi"])
                    or (not r["model"].startswith("adaptive") and r["pair"])):
                raise ValueError("Inconsistent geometry")
            vals = {k:r[k] for k in ("model","logloss","auc","brier","weight3","multi","continued","pair")}
            rows.append(dict(task=row["task"],**vals))
    by = pd.DataFrame(rows).groupby(["task","model"],as_index=False).mean()
    means = by.drop(columns="task").groupby("model",as_index=False).mean().sort_values("logloss")
    scores = by.pivot(index="task",columns="model",values="logloss")
    return dict(tasks=by,means=means,effects=effects(scores))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
