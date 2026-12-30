"""211. Paired ablations of one previously exposed trajectory."""
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from boostpaths.compact_six import CompactBoostSix
from boostpaths.scale_paths.trajectory import Recipe,prepare,select,train,predict,_encode
from research.nominal205 import run as source205


OUT = Path("results/211")
source,old = source205.source,source205.old
MODES = dict(control=Recipe(1),power=Recipe(1,power=1.),scale=Recipe(1,scale=True),
             both=Recipe(1,power=1.,scale=True),independent=Recipe(1,nested=False),
             fine=Recipe(1,bins=240),open=Recipe(1,prior=.95),full=Recipe(1,draws=1.))


@lru_cache(maxsize=1)
def registered():
    prior = {}
    for entry in (old.OUT/"runs.jsonl").read_bytes().splitlines():
        r = json.loads(entry)
        prior.setdefault(r["task"],[]).append(r)
    panel = {}
    for t,pair in prior.items():
        end = sum(w for r in pair for w,n in zip(r["weights"],r["evaluated"],strict=True) if n==768)
        panel[t] = "cap" if end>1. else "rest"
    return prior,panel


def signature():
    source205.locked.verify()
    files = ("research/pilot211/run.py","research/pilot211/plan.md","results/209/manifest.json",
             "results/200/runs.jsonl","research/nominal205/run.py","src/boostpaths/scale_paths/kernel.py",
             "src/boostpaths/scale_paths/trajectory.py")
    prior,panel = registered()
    return dict(order=list(prior),panel=panel,models={k:asdict(v) for k,v in MODES.items()},
                files={p:source.hash_file(p) for p in files})


def jobs():
    prior,panel = registered()
    return [(t,s,o,m) for t,s,o,_ in old.jobs() if s==prior[t][0]["seed"] for m in MODES]


@lru_cache(maxsize=1)
def warm():
    rng = np.random.default_rng(12)
    x,y = rng.normal(size=(350,7)),np.arange(350)%2
    train(prepare(x,96),y,211,2,MODES["scale"])


def fit(job):
    t,s,o,m = job
    spec = MODES[m]
    x,y,z,target,_,val,_ = source205.inputs(t,s,o)[2]
    tr,val = CompactBoostSix()._split(y,val)
    warm()
    begin = time.process_time()
    enc = prepare(x[tr],spec.bins)
    v,n,_ = select(enc,y[tr],x[val],y[val],s+1,768,spec)
    path,q,count = train(prepare(x,spec.bins),y,s+1,n,spec)
    cpu = time.process_time()-begin
    f = predict(path,_encode(z,path[1]))
    return dict(task=t,seed=s,model=m,logloss=float(np.logaddexp(0.,f).mean()-(target*f).mean()),
                auc=float(roc_auc_score(target,f)),valid=float(v[n-1]),evaluated=len(v),rounds=n,
                gate=float(q[1]/max(1.,q[0])),active=float(q[0]),aligned=count,
                slope=float(v[-1]-v[max(0,len(v)-51)]),pred=source.digest(f),curve=source.digest(v),
                cpu=cpu,inputs=source.digest(x,y,z,target,tr,val))


def tables(rows):
    prior,panel = registered()
    for (t,s,_,m),r in zip(jobs(),rows,strict=True):
        if (t,s,m)!=(r["task"],r["seed"],r["model"]):
            raise ValueError((t,s,m))
        b = prior[t][0]
        if m=="control" and (r["valid"],r["rounds"],r["evaluated"])!=(
                b["path_losses"][1],b["rounds"][1],b["evaluated"][1]):
            raise ValueError(("200 baseline",t))
    df = pd.DataFrame(rows)
    if len(df)!=664 or df.groupby("task").inputs.nunique().max()!=1:
        raise ValueError("211 unpaired")
    ref = df[df.model=="control"].set_index("task")
    df["delta"] = df.logloss-df.task.map(ref.logloss)
    df["gain"] = df.auc-df.task.map(ref.auc)
    df["win"] = (df.delta< -1.e-12).astype(int)
    df["loss"] = (df.delta>1.e-12).astype(int)
    df["panel"] = df.task.map(panel)
    means = []
    for p in ("cap","rest","all"):
        block = df if p=="all" else df[df.panel==p]
        means.append(block.drop(columns="seed").groupby("model",as_index=False).mean(numeric_only=True).assign(panel=p))
    return dict(tasks=df,means=pd.concat(means,ignore_index=True))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
