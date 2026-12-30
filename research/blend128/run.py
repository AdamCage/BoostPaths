"""Compare validation perturbations and within-tree controls on two development panels."""
from pathlib import Path
from functools import lru_cache
import copy
import gzip
import json

from research.holdout100 import bench as first
from research.holdout118 import bench as second
from research.joint115 import run as source
from boostpaths.adaptive_paths import AdaptiveTableBase, finalize
import numpy as np
import pandas as pd

OUT = Path("results/128")
ARMS = {
    "adaptive":{}, "ordinary":dict(pairs=0), "axis":dict(mode="axis"), "single":dict(mode="single"),
    "unshrunk":dict(detail_shrink=0.), "raw":dict(shrink=0.), "smooth":dict(shrink=.25),
    "half":dict(amplitude=.5), "cold":dict(temperature=.5), "warm":dict(temperature=2.),
    "survival":dict(coverage=.9), "survival_cold":dict(temperature=.5,coverage=.9),
}
PANELS = {100:first,118:second}


def candidate(name,seed):
    return AdaptiveTableBase(random_state=seed,**ARMS[name])


@lru_cache(maxsize=1)
def history():
    data = {}
    for panel,module in PANELS.items():
        with gzip.open(module.ROOT/"runs.jsonl.gz","rt") as file:
            for r in map(json.loads,file):
                if r["seed"]==module.SEEDS[0] and r["model"]==("joint" if panel==118 else "compact_six"):
                    data[panel,r["task"]] = r
    old = {}
    for r in map(json.loads,Path("results/117/runs.jsonl").read_bytes().splitlines()):
        if r["seed"]==first.SEEDS[0] and r["model"]=="joint":
            old[100,r["task"]] = r
    old.update({k:v for k,v in data.items() if k[0]==118})
    if len(data)!=50 or set(data)!=set(old):
        raise ValueError("Incomplete panels")
    for k,r in old.items():
        if any(data[k][f]!=r[f] for f in ("data_hash","split_hash")):
            raise ValueError("Different historical design")
    return data,old


def jobs():
    data = history()[0]
    return sorted(data,key=lambda k:-data[k]["features"]*data[k]["n_train"])


def signature():
    files = ("research/blend128/plan.md","research/blend128/run.py","src/boostpaths/adaptive_paths.py",
             "src/boostpaths/adaptive_kernel.py","src/boostpaths/adaptive_split.py","results/127/protocol.json",
             "results/100/runs.jsonl.gz","results/117/runs.jsonl","results/118/runs.jsonl.gz")
    return dict(models={k:candidate(k,0).get_params() for k in ARMS},
                inputs=[m.locked(False)[1] for m in PANELS.values()],jobs=[list(k) for k in jobs()],
                files={p:source.hash_file(p) for p in files})


def prefix(path,n):
    out = copy.copy(path)
    out.n_estimators = int(n)
    if hasattr(out,"steps_"):
        out.steps_ = copy.deepcopy(path.steps_[:n])
        out.n_estimators_ = int(n)
    else:
        out.estimators_ = copy.deepcopy(path.estimators_[:n])
        out.rounds_ = int(n)
    return out


def key(model,i):
    return (i,model.mode,model.detail_shrink) if i==2 else (i,)


def shared(models,x,y,tr,val):
    a,b = x[tr],y[tr]
    valid = x[val],y[val]
    trial,limits,reps = {},{},{}
    for model in models.values():
        keys = [key(model,i) for i in range(6)]
        for i,k in enumerate(keys):
            if k not in trial:
                trial[k] = model._fit_curve(i,a,b,valid)
                reps[k] = model
        curves,trace = zip(*(trial[k] for k in keys))
        model.validation_curves_ = curves
        model.weights_,model.conditional_ = model.select(curves,trace,valid[1])
        model.rounds_ = np.array(list(map(len,model.conditional_)))
        for k,r in zip(keys,model.rounds_,strict=True):
            limits[k] = max(limits.get(k,0),int(r))
    paths = {k:reps[k]._refit(k[0],n,len(tr),x,y) for k,n in limits.items()}
    for name,model in models.items():
        model.classes_ = np.arange(2)
        model.n_features_in_ = x.shape[1]
        model.estimators_ = [prefix(paths[key(model,i)],n) for i,n in enumerate(model.rounds_)]
        model.retention_ = finalize(model.estimators_,model.conditional_,x,model.shrink)
        yield name,model


def fit(job):
    panel,task = job
    source_panel = PANELS[panel]
    ref = history()[0][job]
    seed = ref["seed"]
    meta,data,_ = source_panel.prepare(task,seed,bool(ref["categorical"]))
    if any(meta[q]!=ref[q] for q in first.IDENTITY):
        raise ValueError("Different development data")
    x,y,test,yt,tr,val,groups,_ = data
    models = {k:candidate(k,seed) for k in ARMS}
    rows = []
    for name,m in shared(models,x,y,tr,val):
        raw = m.decision_function(test)
        base,phi = m.explain(test[:32],reference=x[0],groups=groups)
        mass = -np.sort(-np.abs(phi),axis=1)
        size = np.where(mass.sum(1)>1e-10,1+(mass.cumsum(1)<.9*mass.sum(1)[:,None]).sum(1),phi.shape[1])
        r = dict(model=name,raw_hash=source.digest(raw),curves_hash=source.digest(*m.validation_curves_),
                 rounds=m.rounds_.tolist(),weights=m.weights_.tolist(),steps=int(m.rounds_.sum()),
                 weight3=m.weights_[2],fraction90=float(size.mean()/phi.shape[1]),
                 conditional_hash=source.digest(*m.conditional_),error=float(abs(base+phi.sum(1)-raw[:len(phi)]).max()),
                 **first.previous.metrics(raw,yt))
        rows.append(r)
    return dict(task=task,panel=panel,data_hash=meta["data_hash"],fits=rows)


def tables(data):
    if [(r["panel"],r["task"]) for r in data]!=jobs():
        raise ValueError("Wrong task order")
    rows = []
    for item in data:
        panel,task = k = item["panel"],item["task"]
        parent = history()[1][k]
        if (parent["data_hash"]!=item["data_hash"] or
                [r["model"] for r in item["fits"]]!=list(ARMS)):
            raise ValueError("Incorrect comparison")
        for r in item["fits"]:
            if (r["error"]>1e-8 or not np.isfinite(r["logloss"]) or
                    not np.isclose(sum(r["weights"]),1.) or len(r["rounds"])!=6):
                raise ValueError("Invalid logs")
            row = {f:v for f,v in r.items() if f not in ("rounds","weights")}
            rows.append(dict(panel=panel,task=task,**row,prior=parent["logloss"],
                             delta=r["logloss"]-parent["logloss"]))
    df = pd.DataFrame(rows)
    df["win"] = (df.delta<-1e-12).astype(int)
    columns = ["logloss","prior","delta","auc","brier","fraction90","weight3","steps"]
    def aggregate(by):
        m = df.groupby(by)
        avg = m[columns].mean()
        avg["wins"] = m.win.sum()
        return avg.reset_index().sort_values("logloss")
    return dict(tasks=df,means=aggregate("model"),panels=aggregate(["panel","model"]))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
