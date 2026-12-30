"""218. Apply the new estimators to the previously opened 203 tasks."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from research.scaled212 import run as prior
from research.fresh203 import run as panel
from boostpaths.projected_paths import ProjectedRouteBoost
from boostpaths.scale_paths import ScalePathBoost
from boostpaths.fast_routes import CompiledAligned

OUT = Path("results/218")
source,bench = panel.source,panel.bench
MODELS = ("aligned","scaled","joint","projected","double")
PAIRS = [(m,r) for m in MODELS[1:] for r in ("aligned","scaled",*bench.LIBS) if m!=r]
FIELDS = ("task","model","logloss","auc","brier","fraction90","top3","mask_win","cpu")


def signature():
    if prior.signature()!=json.loads((prior.OUT/"protocol.json").read_bytes()):
        raise ValueError("212 changed")
    old = json.loads((panel.OUT/"protocol.json").read_bytes())
    files = ("research/transfer218/plan.md","research/transfer218/run.py","results/203/protocol.json",
             "results/203/runs.jsonl","results/203/tasks.csv","results/212/protocol.json","results/216/means.csv",
             "results/217/primary.csv","research/cpu202/bench.py","research/fresh203/run.py",
             "src/boostpaths/prefix_paths/kernel.py","src/boostpaths/fast_routes/snapshot.py",
             *(f"src/boostpaths/projected_paths/{p}.py" for p in ("__init__","kernel","path","ensemble")))
    return dict(order=old["order"],cap=old["cap"],seeds=old["seeds"],models=list(MODELS),
                comparisons=list(map(list,PAIRS)),files={f:source.hash_file(f) for f in files})


def jobs():
    cfg = json.loads((panel.OUT/"protocol.json").read_bytes())
    return [(t,s,m) for t in cfg["order"] for s in cfg["seeds"] for m in MODELS]


def estimator(m,s,n):
    if m in ("projected","double"):
        return ProjectedRouteBoost(random_state=s,n_estimators=n,share=(1,) if m=="projected" else (1,5))
    recipes,strength = prior.PROFILES[m]
    return ScalePathBoost(random_state=s,n_estimators=n,recipes=recipes,strength=strength)


def fit(job):
    t,s,m = job
    data,meta = panel.load(t)
    reduced,ident = bench.design(data,t,s)
    x,y,_,_,tr,val,g = reduced
    prior.warm()
    if m in ("projected","double"):
        estimator(m,s,1).fit(np.random.default_rng(s).normal(size=(256,8)),np.arange(256)%2)
    a = estimator(m,s,panel.seal.CAP)
    start = time.process_time()
    a.fit(x,y,groups=g,validation_indices=val)
    cpu = time.process_time()-start
    stats = dict(**ident,**bench.lock.base.info(a),path_losses=a.validation_loss_.tolist(),
                 slack=a.slack_,cutoff=a.threshold_,gates=a.pruning_stats_.tolist(),
                 drift=a.mean_drift_,shift=a.rms_shift_,aligned=a.aligned_counts_.tolist(),
                 structure=bench.lock.base.structure(a),initial=a.initial_weights_.tolist(),
                 common=getattr(a,"common_probabilities_",np.zeros((6,4))).tolist())
    snap = CompiledAligned().capture(a)
    row = bench.lock.base.record(data,meta,panel.seal.SEEDS,job,snap,stats,cpu)
    bench.lock.old.old.check_record(row,job,{**ident,**meta},panel.seal.CAP)
    return row


def tables(rows):
    baseline = {(v["task"],v["seed"]):v["records"]["aligned"]
                for v in map(json.loads,(panel.OUT/"runs.jsonl").read_bytes().splitlines())}
    pairs = {}
    for (t,s,m),r in zip(jobs(),rows,strict=True):
        if (r["task"],r["seed"],r["model"])!=(t,s,m):
            raise ValueError(("218 identity",t,s,m))
        b = baseline[t,s]
        control = b if m=="aligned" else ("data_hash","split_hash","design_hash","training_hash")
        for k in control:
            if b[k]!=r[k]:
                raise ValueError(("203 control",t,s,m,k))
        pairs.setdefault((t,m),[]).append(r)
    points = []
    for pair in pairs.values():
        p = bench.lock.base.combine(pair)
        points.append({k:p[k] for k in FIELDS})
    old = pd.read_csv(panel.OUT/"tasks.csv")
    tasks,means,effects = [],[],[]
    for phase in ("fixed","tuned"):
        libs = old[(old.phase==phase)&old.model.isin(bench.LIBS)][list(FIELDS)]
        df = pd.concat([pd.DataFrame(points),libs],ignore_index=True)
        df["rank"] = df.groupby("task").logloss.rank()
        tasks.append(df.assign(phase=phase))
        means.append(df.groupby("model",as_index=False).mean(numeric_only=True).assign(phase=phase))
        effects.extend(bench.lock.base.effects(df,phase,PAIRS))
    return dict(tasks=pd.concat(tasks,ignore_index=True),means=pd.concat(means,ignore_index=True),
                effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
