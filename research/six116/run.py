"""Share six-path training for validation, tree projection and search ablations."""
import copy
import gzip
import json
from pathlib import Path

from research.holdout100 import bench
from research.joint115 import run as source
from boostpaths.joint_six import PairedPredicateBoostSix, regularize
from boostpaths.pathcontrast import path_weights
import numpy as np
import pandas as pd

OUT = Path("results/116")
SEED = 100011
MODES = {
    "joint":{}, "axis":dict(mode="axis"), "greedy":dict(mode="greedy"),
    "contrast":dict(mode="contrast"), "compact":dict(mode="compact"),
    "nofocus":dict(focus=False), "raw":dict(temperature=1.,shrink=0.),
    "cool":dict(temperature=1.), "unsmoothed":dict(shrink=0.),
    "warm":dict(temperature=4.), "stronger":dict(shrink=.25),
    "prior":dict(focus=False,mode="compact",temperature=1.,shrink=0.),
}


def candidate(name,seed=SEED,**kwargs):
    return PairedPredicateBoostSix(random_state=seed,**MODES[name],**kwargs)


def signature():
    files = ("research/six116/run.py","research/six116/plan.md","results/115/protocol.json",
             "src/boostpaths/joint_six.py","src/boostpaths/tail_tree.py",
             "src/boostpaths/geometry_six.py","src/boostpaths/retention.py",
             "research/holdout100/bench.py","results/100/checksums.json")
    return dict(tasks=jobs(),seed=SEED,methods={n:candidate(n).get_params() for n in MODES},
                prior=source.signature(),sources={p:source.hash_file(p) for p in files})


def registry():
    with gzip.open(bench.ROOT/"runs.jsonl.gz","rt") as file:
        return {r["task"]:r for r in map(json.loads,file)
                if r["seed"]==SEED and r["model"]=="compact_six"}


def jobs():
    registry_ = registry()
    return sorted(registry_,key=lambda k:-registry_[k]["n_train"]*registry_[k]["features"])


def path_key(model,i,n):
    if i==3:
        return (i,model.mode)
    if i==5:
        return (i,model.focus and n>=2048)
    return (i,None)


def short(path,n):
    result = copy.copy(path)
    result.n_estimators = int(n)
    if hasattr(path,"steps_"):
        result.steps_ = copy.deepcopy(path.steps_[:n])
        result.n_estimators_ = int(n)
    else:
        result.estimators_ = path.estimators_[:n]
        result.rounds_ = int(n)
    return result


def shared(models,x,y,tr,val):
    n = len(tr)
    a,b = x[tr],y[tr]
    valid = x[val],y[val]
    curves, lengths, prototype = {}, {}, {}
    for model in models.values():
        keys = [path_key(model,i,n) for i in range(6)]
        for i,k in enumerate(keys):
            if k not in curves:
                curves[k] = model._path(i,model.n_estimators,n,a,b,valid)
                prototype[k] = model
        model.validation_curves_ = [curves[k] for k in keys]
        model.rounds_,model.weights_ = path_weights(model.validation_curves_,len(val)/model.temperature)
        for k,r in zip(keys,model.rounds_,strict=True):
            lengths[k] = max(lengths.get(k,0),int(r))
    paths = {k:prototype[k]._path(k[0],r,n,x,y) for k,r in lengths.items()}
    for name,model in models.items():
        model.classes_ = np.arange(2)
        model.n_features_in_ = x.shape[1]
        model.estimators_ = [short(paths[path_key(model,i,n)],r) for i,r in enumerate(model.rounds_)]
        model.retention_ = regularize(model.estimators_,x,model.shrink)
        yield name,model


def fit(task):
    ref = registry()[task]
    meta, inputs, _ = bench.prepare(task,SEED,bool(ref["categorical"]))
    if any(meta[k]!=ref[k] for k in bench.IDENTITY):
        raise ValueError("Different input")
    x,y,test,yt,tr,val,groups,_ = inputs
    models = {n:candidate(n) for n in MODES}
    data = []
    for name,model in shared(models,x,y,tr,val):
        f = model.decision_function(test)
        base, phi = model.explain(test[:32],reference=x[0],groups=groups)
        error = float(np.max(np.abs(f[:len(phi)]-base-phi.sum(axis=1))))
        cdf = np.sort(abs(phi),axis=1)[:,::-1].cumsum(axis=1)
        frac = np.where(cdf[:,-1]<=1e-10,1.,
                        (1+np.sum(cdf<.9*cdf[:,[-1]],axis=1))/phi.shape[1])
        data.append(dict(task=task,model=name,raw_hash=source.digest(f),
                 curves_hash=source.digest(*model.validation_curves_),data_hash=meta["data_hash"],
                 rounds=model.rounds_.tolist(),weights=model.weights_.tolist(),
                 weight4=float(model.weights_[3]),fraction90=float(frac.mean()),error=error,
                 **bench.previous.metrics(f,yt)))
    return dict(task=task,fits=data)


def tables(rows):
    groups = [row["fits"] for row in rows]
    refs = registry()
    if [g[0]["task"] for g in groups]!=jobs() or len(groups)!=26:
        raise ValueError("Incomplete panel")
    for group in groups:
        task = group[0]["task"]
        if ([r["model"] for r in group]!=list(MODES)
            or any(r["task"]!=task or r["data_hash"]!=refs[task]["data_hash"]
                   or not 0<=r["error"]<1e-9 for r in group)
            or group[-1]["raw_hash"]!=refs[task]["raw_hash"]):
            raise ValueError(("Unpaired fit or changed precursor",task))
    frame = pd.DataFrame([r for g in groups for r in g]).drop(columns=["rounds","weights"])
    means = frame.groupby("model")[["logloss","auc","brier","fraction90","weight4"]].mean()
    loss = frame.pivot(index="task",columns="model",values="logloss")
    means["delta"] = means.logloss - means.loc["joint","logloss"]
    means["wins_vs_joint"] = (loss.sub(loss.joint,axis=0)<-1e-12).sum()
    return dict(tasks=frame,means=means.sort_values("logloss").reset_index())


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
