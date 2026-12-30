"""205. Compare raw indicator expansion, block contraction and residual-based ordering."""
import json
from functools import lru_cache
from pathlib import Path
import time
import numpy as np
import pandas as pd

from research.real200 import run as old
from research.seal201 import locked
from boostpaths.field_routes import FieldRouteBoost
from boostpaths.field_routes.codec import blocks,encode

OUT = Path("results/205")
source,lock,pilot = old.source,old.lock,old.pilot
MODES = ("compact","pilot","separate")
PAIRS = (("separate","compact"),("separate","pilot"),*((m,"aligned") for m in MODES),
         *(("separate",m) for m in lock.old.LIBS))


@lru_cache(maxsize=3)
def inputs(t,s,o):
    if o!=-1:
        return pilot.inputs(t,s,o)
    data,meta = old.field.load(t)
    reduced,ix = lock.old.drop.perturb(data,t,s)
    return data,meta,reduced,ix,lock.SEEDS


def signature():
    locked.verify()
    known = {}
    for t,s,o,_ in old.jobs():
        if t in known:
            continue
        x,y,z,target,a,b,g = inputs(t,s,o)[0]
        parts = blocks(x[a],g)
        widths = [len(body) for body in parts if len(body)>1]
        if widths:
            encode(z,parts)
            encode(x,parts)
            known[t] = dict(widths=widths,features=len(parts),original=len(g))
    files = ("research/nominal205/run.py","research/nominal205/plan.md","results/201/protocol.json",
             "results/200/protocol.json","results/200/runs.jsonl","results/200/tasks.csv",
             *(f"src/boostpaths/field_routes/{m}.py" for m in ("__init__","codec","model","ranks","effects")))
    return dict(order=list(known),data=known,models=list(MODES),
                files={p:source.hash_file(p) for p in files})


def jobs():
    registry = json.loads((OUT/"protocol.json").read_bytes())["data"]
    return [(t,s,o,m) for t,s,o,_ in old.jobs() if t in registry for m in MODES]


@lru_cache(maxsize=1)
def warm():
    old.warm()
    x = np.random.default_rng(205).normal(size=(360,7))
    x[:,0] = x[:,0]>0
    x[:,1] = 1.-x[:,0]
    groups = np.r_[0,np.arange(6)]
    m = FieldRouteBoost(n_estimators=2).fit(x,np.arange(360)%2,groups=groups)
    m.explain(x[:3],reference=x[5])


def fit(job):
    t,s,o,m = job
    data,meta,reduced,ix,seeds = inputs(t,s,o)
    x,y,_,_,tr,val,g = reduced
    warm()
    start = time.process_time()
    estimator = FieldRouteBoost(policy=m,random_state=s).fit(x,y,groups=g,validation_indices=val)
    cpu = time.process_time()-start
    core = estimator.core_
    stats = dict(**lock.base.info(core),path_losses=core.validation_loss_.tolist(),
                 gates=core.pruning_stats_.tolist(),cutoff=core.threshold_,
                 drift=core.mean_drift_,shift=core.rms_shift_,retained=len(x),
                 training_hash=source.digest(ix,tr,val),slack=core.slack_,
                 structure=lock.base.structure(core),bodies=[list(b) for b in estimator.bodies_])
    r = lock.base.record(data,meta,seeds,(t,s,m),estimator,stats,cpu)
    lock.old.old.check_record(r,(t,s,m),meta,768)
    return r


def tables(rows):
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    ref = {(r["task"],r["seed"]):r for r in map(json.loads,(old.OUT/"runs.jsonl").read_bytes().splitlines())}
    pairs = {}
    for job,r in zip(jobs(),rows,strict=True):
        t,s,o,m = job
        other = ref[t,s]
        if ((r["task"],r["seed"],r["model"])!=(t,s,m) or not abs(r["drift"])<=1.e-10 or
                any(r[k]!=other[k] for k in ("data_hash","split_hash","design_hash","groups_hash",
                                              "slack","training_hash","retained"))):
            raise ValueError(("205 pairing",job))
        parts = r["bodies"]
        if ([len(b) for b in parts if len(b)>1]!=cfg["data"][t]["widths"] or
                sorted(i for b in parts for i in b)!=list(range(r["features"]))):
            raise ValueError(("205 changed groups",job))
        pairs.setdefault((t,m),[]).append(r)
    old_tasks = pd.read_csv(old.OUT/"tasks.csv")
    points = old_tasks[old_tasks.task.isin(cfg["order"]) & (old_tasks.model!="shared")][list(old.FIELDS)].to_dict("records")
    for pair in pairs.values():
        v = lock.base.combine(pair)
        points.append({k:v[k] for k in old.FIELDS})
    df = pd.DataFrame(points)
    df["panel"] = df.task.map({t:"large" if max(v["widths"])>=12 else "small" for t,v in cfg["data"].items()})
    df["rank"] = df.groupby("task").logloss.rank()
    means,effects = [],[]
    for name in ("all","large","small"):
        view = df if name=="all" else df[df.panel==name]
        means.append(view.groupby("model",as_index=False).mean(numeric_only=True).assign(panel=name))
        effects.extend(lock.base.effects(view,name,PAIRS))
    return dict(tasks=df,means=pd.concat(means,ignore_index=True),effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
