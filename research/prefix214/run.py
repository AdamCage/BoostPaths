"""214. Cross the split criterion and the depth of shared effects."""
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from boostpaths.prefix_paths.path import Prefix,train
from research.pilot211 import run as pilot


OUT = Path("results/214")
source = pilot.source
MODES = {p+"_"+q:Prefix(cut=k,integrated=i) for p,i in (("gain",False),("bf",True))
         for q,k in (("local",0),("prefix",-1),("common",-2))}


def signature():
    if pilot.signature()!=json.loads((pilot.OUT/"protocol.json").read_bytes()):
        raise ValueError("211 signature changed")
    files = ("research/prefix214/plan.md","research/prefix214/run.py","results/211/protocol.json",
             "results/211/runs.jsonl",*(f"src/boostpaths/prefix_paths/{p}.py" for p in ("kernel","path","search")))
    prior,panel = pilot.registered()
    return dict(order=list(prior),panel=panel,models={k:asdict(v) for k,v in MODES.items()},
                files={p:source.hash_file(p) for p in files})


def jobs():
    return [(t,s,o,m) for t,s,o,k in pilot.jobs() if k=="scale" for m in MODES]


@lru_cache(maxsize=1)
def warm():
    rng = np.random.default_rng(42)
    x,y = rng.normal(size=(500,8)),np.arange(500)%2
    train(pilot.prepare(x,96),y,214,3,MODES["bf_prefix"])


def fit(job):
    t,s,o,m = job
    spec = MODES[m]
    x,y,z,target,_,val,_ = pilot.source205.inputs(t,s,o)[2]
    tr,val = pilot.CompactBoostSix()._split(y,val)
    warm()
    begin = time.process_time()
    enc = pilot.prepare(x[tr],spec.bins)
    v,n,_ = train(enc,y[tr],s+1,768,spec,(pilot._encode(x[val],enc[1]),y[val]))
    path,q,count,w = train(pilot.prepare(x,spec.bins),y,s+1,n,spec)
    cpu = time.process_time()-begin
    f = pilot.predict(path,pilot._encode(z,path[1]))
    return dict(task=t,seed=s,model=m,logloss=float(np.logaddexp(0.,f).mean()-(target*f).mean()),
                auc=float(roc_auc_score(target,f)),valid=float(v[n-1]),evaluated=len(v),rounds=n,
                gate=float(q[1]/max(1.,q[0])),active=float(q[0]),aligned=count,
                slope=float(v[-1]-v[max(0,len(v)-51)]),pred=source.digest(f),curve=source.digest(v),
                cpu=cpu,inputs=source.digest(x,y,z,target,tr,val),posterior=w.tolist(),
                depth=float(np.mean([len(tree.fanout) for tree in path[3]])),
                joint=sum(any(node[0]>1 for node in tree.nodes) for tree in path[3]))


def controls():
    return {r["task"]:r for r in map(json.loads,(pilot.OUT/"runs.jsonl").read_bytes().splitlines())
            if r["model"]=="scale"}


def tables(rows):
    control = controls()
    for (t,s,_,m),r in zip(jobs(),rows,strict=True):
        if (t,s,m,control[t]["inputs"])!=(r["task"],r["seed"],r["model"],r["inputs"]):
            raise ValueError(("214 paired design",t,s,m))
        if abs(sum(r["posterior"])-1)>1.e-10:
            raise ValueError(("214 probability",t))
    df = pd.DataFrame([dict({k:v for k,v in r.items() if k!="posterior"},
                            prefix=sum(i*v for i,v in enumerate(r["posterior"]))) for r in rows])
    df["panel"] = df.task.map(pilot.registered()[1])
    df["delta"] = df.logloss-df.task.map({t:r["logloss"] for t,r in control.items()})
    df["win"] = (df.delta< -1.e-12).astype(int)
    local = {(r["task"],r["model"].split("_")[0]):r["logloss"] for r in rows if r["model"].endswith("_local")}
    df["vs_local"] = [r["logloss"]-local[r["task"],r["model"].split("_")[0]] for r in rows]
    df["better"] = (df.vs_local< -1.e-12).astype(int)
    means = []
    for p in ("cap","rest","all"):
        block = df if p=="all" else df[df.panel==p]
        means.append(block.drop(columns="seed").groupby("model",as_index=False).mean(numeric_only=True).assign(panel=p))
    return dict(tasks=df,means=pd.concat(means,ignore_index=True))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
