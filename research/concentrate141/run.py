"""Replicate 139 on the two remaining outer designs of the opened panel 131."""
from functools import lru_cache
import gzip
import json
from pathlib import Path
import time

from research.concentrate139 import run as one
import numpy as np
import pandas as pd

bench,match,source = one.bench,one.match,one.source
OUT = Path("results/141")
ARMS = one.ARMS
OUTERS = bench.SEEDS[1:]


@lru_cache(maxsize=1)
def control():
    with gzip.open(bench.ROOT/"runs.jsonl.gz","rt") as file:
        return {(r["task"],r["seed"]):r for r in map(json.loads,file) if r["model"]=="adaptive"}


def jobs():
    panel = bench.locked(False)[0]
    return [(t,j,s) for t in sorted(panel["tasks"],key=lambda t:-panel["rows"][t])
            for j in OUTERS for s in (j,j+3)]


def signature():
    return dict(source=one.signature(),jobs=[list(k) for k in jobs()],
                files={p:source.hash_file(p) for p in ("research/concentrate141/plan.md",
                    "research/concentrate141/run.py","results/131/runs.jsonl.gz","results/139/runs.jsonl")})


def fit(job):
    t,j,s = job
    ref = control()[t,j]
    meta,data,_ = bench.prepare(t,j,bool(ref["categorical"]))
    x,y,test,yt,tr,val,g,_ = data
    if any(meta[k]!=v for k,v in ref.items() if k in meta):
        raise ValueError("Changed inputs")
    start = time.process_time()
    models,parts = [],[]
    for seed in one.ConcentratedTableBoost(random_state=s).seeds():
        a,b = bench.previous.split(x,y,seed)
        m = one.AdaptiveTableBoost(random_state=seed).fit(x,y,validation_indices=b)
        models.append(m)
        raw = m.decision_function(test)
        parts.append(dict(seed=seed,split_hash=bench.digest(a,b),raw_hash=bench.digest(raw),
                          weights=m.weights_.tolist(),rounds=m.rounds_.tolist(),
                          curves_hash=bench.digest(*m.validation_curves_),
                          conditional_hash=bench.digest(*m.conditional_),**bench.previous.metrics(raw,yt)))
    cpu = time.process_time()-start
    fits = []
    for name,v in ARMS.items():
        clf = one.ConcentratedTableBoost(random_state=s,threshold=v)._combine(models,x,np.array([0,1]),g)
        raw = clf.decision_function(test)
        rec = match.collect(t,match.SEEDS[int(s!=j)],"tail",clf,x,y,test,g)
        fits.append(dict(model=name,raw_hash=bench.digest(raw),keep=clf.field_retention_.tolist(),
                         explain=rec,**bench.previous.metrics(raw,yt)))
    return dict(task=t,outer=j,seed=s,parts=parts,cpu=cpu,fits=fits,design_hash=rec["design_hash"],
                split_hash=parts[0]["split_hash"],**{k:meta[k] for k in one.audit.SHARED})


def tables(data):
    if list(ARMS.values())[0]!=0 or [(r["task"],r["outer"],r["seed"]) for r in data]!=jobs():
        raise ValueError("Coverage")
    grouped,designs = {},{}
    for r in data:
        t,j,s = r["task"],r["outer"],r["seed"]
        ref = control()[t,j]
        if (any(r[k]!=ref[k] for k in one.audit.SHARED)
                or [p["seed"] for p in r["parts"]]!=list(one.ConcentratedTableBoost(random_state=s).seeds())
                or [f["model"] for f in r["fits"]]!=list(ARMS) or
                designs.setdefault((t,j),r["design_hash"])!=r["design_hash"]):
            raise ValueError("Different data or design")
        if s==j and any(r["parts"][0][k]!=ref[k] for k in
                ("raw_hash","pred_hash","curves_hash","weights","rounds","conditional_hash","split_hash")):
            raise ValueError("Primary prediction changed")
        for f in r["fits"]:
            e = f["explain"]
            if (e["design_hash"]!=r["design_hash"] or e["raw_hash"]!=f["raw_hash"] or not e["eligible"]
                    or e["seed"]!=match.SEEDS[int(s!=j)] or max(e["group_error"],e["error"])>=1e-8
                    or len(f["keep"])!=ref["groups"] or not 0<=min(f["keep"])<=max(f["keep"])<=1):
                raise ValueError("Wrong attribution")
            grouped[t,j,s,f["model"]] = dict(f,task=t,n_test=ref["n_test"],features=ref["features"],
                                            single=r["parts"][0]["logloss"],model="tail")
    rows = []
    for t,j in sorted(designs):
        for name in ARMS:
            a,b = [grouped[t,j,s,name] for s in (j,j+3)]
            row = dict(match.pair(a,b),model=name,outer=j)
            for k in ("logloss","single","auc","brier"):
                row[k] = (a[k]+b[k])/2
            row["retention"] = float(np.mean([a["keep"],b["keep"]]))
            rows.append(row)
    tasks = pd.DataFrame(rows)
    means = tasks.groupby(["outer","model"],as_index=False)[["logloss","single","auc","brier",
                        "fraction90","top3","mask_win","exact_fraction90","exact_top3","exact_mask_win"]].mean()
    return dict(tasks=tasks,means=means)


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
