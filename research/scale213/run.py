"""213. Two path budgets on a million training rows."""
import json
from pathlib import Path
import time
from unittest.mock import patch

import pandas as pd

from research.scaled212 import run as paths
from research.export204 import run as bench

scale = bench.scale
lock,source = scale.lock,scale.source
OUT = Path("results/213")
MODELS = ("aligned","scaled","joint",*paths.LIBS)
CAPS = (144,48)


def signature():
    if paths.signature()!=json.loads((paths.OUT/"protocol.json").read_bytes()):
        raise ValueError("212 inputs changed")
    if scale.signature()!=json.loads((scale.OUT/"protocol.json").read_bytes()):
        raise ValueError("195 inputs changed")
    files = ("research/scale213/plan.md","research/scale213/run.py","results/195/runs.jsonl",
             "results/204/runs.jsonl","results/212/protocol.json","research/export204/run.py",
             "src/boostpaths/fast_routes/snapshot.py","results/195/protocol.json")
    return dict(order=list(MODELS),caps=list(CAPS),seed=scale.SEED,data=scale.old.panel.details(),
                files={f:source.hash_file(f) for f in files})


def jobs():
    return [(n,m) for n in CAPS for m in MODELS]


def fit(job):
    n,m = job
    lib = m in paths.LIBS
    if lib:
        lock.warm(m)
    else:
        paths.warm()
    data,s,_ = bench.load(scale.TASK)
    x,y,test,yt,tr,val,g = data
    meta = lock.suite.metadata(scale.TASK,data)
    rss0 = scale.old.old.large.peak_mib()
    key = scale.TASK,s,m
    start = time.process_time()
    if lib:
        with patch.object(lock.old,"CAP",n):
            model,details = lock.old.library(m,s,data,.0005)
    else:
        recipes,strength = paths.PROFILES[m]
        a = paths.ScalePathBoost(n_estimators=n,random_state=s,recipes=recipes,strength=strength)
        a.fit(x,y,validation_indices=val,groups=g)
        details = dict(**lock.base.info(a),path_losses=a.validation_loss_.tolist(),
                       gates=a.pruning_stats_.tolist(),cutoff=a.threshold_,initial=a.initial_weights_.tolist(),
                       drift=a.mean_drift_,shift=a.rms_shift_,aligned=a.aligned_counts_.tolist())
        model = paths.CompiledAligned().capture(a)
    cpu = time.process_time()-start
    rss1 = scale.old.old.large.peak_mib()
    details.update(retained=len(x),slack=.0005,training_hash=source.digest(tr,val),cap=n)
    row = lock.base.record(data,meta,(s,),key,model,details,cpu)
    row["rss"] = dict(pre=rss0,fit=rss1,end=scale.old.old.large.peak_mib())
    lock.old.check(key,dict(row,weights=row.get("initial",row["weights"])),meta)
    return row


def tables(rows):
    reports = []
    prev = {v["model"]:v["pred_hash"] for v in map(json.loads,(scale.OUT/"runs.jsonl").read_bytes().splitlines())}
    prev["aligned"] = next(v["pred_hash"] for v in map(json.loads,(bench.OUT/"runs.jsonl").read_bytes().splitlines())
                           if v["task"]==scale.TASK)
    for (n,m),r in zip(jobs(),rows,strict=True):
        if (n,m)!=(r["cap"],r["model"]) or max(r["evaluated"])>n or r["n_train"]<=1_000_000:
            raise ValueError("Scale or capacity mismatch")
        if n==48 and m in prev and r["pred_hash"]!=prev[m]:
            raise ValueError(("Reference predictions",m))
        if any(rows[0][k]!=r[k] for k in ("data_hash","split_hash","design_hash","training_hash")):
            raise ValueError("Unpaired task")
        attr = r["attribution"]
        reports.append(dict(cap=n,model=m,logloss=r["logloss"],auc=r["auc"],brier=r["brier"],cpu=r["cpu"],
                            fit_mib=r["rss"]["fit"],predict=r["predict"],explain=r["explain"]["seconds"],
                            selected=sum(r["rounds"]),at_cap=r["rounds"].count(n),
                            fraction90=attr["size_sum"]/(r["n"]*r["groups"]),error=attr["error"]))
    return dict(means=pd.DataFrame(reports))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
