"""139. Compare repeated fits with and without grouped concentration."""
from functools import lru_cache
import gzip
import json
from pathlib import Path
import time

from research.audit132 import run as audit
from research.joint115 import run as source
from boostpaths.adaptive_table import AdaptiveTableBoost
from boostpaths.concentrated import ConcentratedTableBoost
import numpy as np
import pandas as pd

bench,match = audit.bench,audit.match
OUT = Path("results/139")
ARMS = {"mean":0.,"concentrated":.65}


@lru_cache(maxsize=1)
def control():
    with gzip.open(audit.ROOT/"runs.jsonl.gz","rt") as file:
        return {(r["task"],r["seed"]):r for r in map(json.loads,file) if r["model"]=="adaptive"}


def jobs():
    panel = bench.locked(False)[0]
    return [(t,s) for t in sorted(panel["tasks"],key=lambda t:-panel["rows"][t]) for s in audit.SEEDS]


def signature():
    return dict(models={k:ConcentratedTableBoost(threshold=v).get_params() for k,v in ARMS.items()},
                source=bench.locked(False)[1],files={p:source.hash_file(p) for p in
                    ("research/concentrate139/run.py","research/concentrate139/plan.md",
                     "research/audit132/run.py","src/boostpaths/averaged.py","src/boostpaths/concentrated.py",
                     "results/132/protocol.json","results/132/runs.jsonl.gz","results/132/tasks.csv")})


def fit(job):
    t,s = job
    ref = control()[job]
    meta,data,_ = bench.prepare(t,audit.SEEDS[0],bool(ref["categorical"]))
    x,y,test,yt,tr,val,g,_ = data
    if any(meta[k]!=ref[k] for k in audit.SHARED):
        raise ValueError("Changed inputs")
    start = time.process_time()
    models,parts = [],[]
    for seed in ConcentratedTableBoost(random_state=s).seeds():
        a,b = bench.previous.split(x,y,seed)
        m = AdaptiveTableBoost(random_state=seed).fit(x,y,validation_indices=b)
        models.append(m)
        raw = m.decision_function(test)
        parts.append(dict(seed=seed,split_hash=bench.digest(a,b),raw_hash=bench.digest(raw),
                          weights=m.weights_.tolist(),rounds=m.rounds_.tolist(),
                          curves_hash=bench.digest(*m.validation_curves_),
                          conditional_hash=bench.digest(*m.conditional_),**bench.previous.metrics(raw,yt)))
    cpu = time.process_time()-start
    # Zero threshold is an identity. Score that control before modifying the same trees.
    fits = []
    for name,v in ARMS.items():
        clf = ConcentratedTableBoost(random_state=s,threshold=v)._combine(models,x,np.array([0,1]),g)
        raw = clf.decision_function(test)
        rec = match.collect(t,audit.SLOTS[s],"tail",clf,x,y,test,g)
        fits.append(dict(model=name,raw_hash=bench.digest(raw),keep=clf.field_retention_.tolist(),
                         explain=rec,**bench.previous.metrics(raw,yt)))
    return dict(task=t,seed=s,parts=parts,cpu=cpu,fits=fits)


def tables(data):
    if list(ARMS.values())[0]!=0 or [(r["task"],r["seed"]) for r in data]!=jobs():
        raise ValueError("Unexpected model sequence")
    rows = {name:{} for name in ARMS}
    for r in data:
        t,s = key = r["task"],r["seed"]
        prev = control()[key]
        if (any(r["parts"][0][k]!=prev[k] for k in ("split_hash","curves_hash","rounds","weights",
                "raw_hash","pred_hash","conditional_hash")) or
                [p["seed"] for p in r["parts"]]!=list(ConcentratedTableBoost(random_state=s).seeds()) or
                [f["model"] for f in r["fits"]]!=list(ARMS)):
            raise ValueError("Changed reference prediction")
        for f in r["fits"]:
            e = f["explain"]
            if (e["design_hash"]!=prev["explain"]["design_hash"] or e["raw_hash"]!=f["raw_hash"]
                    or e["group_error"]>=1e-8 or e["error"]>=1e-8 or
                    len(f["keep"])!=prev["groups"] or not 0<=min(f["keep"])<=max(f["keep"])<=1):
                raise ValueError("Invalid explanation")
            if f["model"]=="mean" and (min(f["keep"])!=1. or
                    f["logloss"]>np.mean([p["logloss"] for p in r["parts"]])+1e-10):
                raise ValueError("Changed averaging control")
            rows[f["model"]][key] = dict(f,task=t,n_test=prev["n_test"],features=prev["features"],
                                         single=r["parts"][0]["logloss"],model="tail")
    controls = pd.read_csv(audit.ROOT/"tasks.csv")
    controls = controls[controls.model!="paired"].replace({"model":{"adaptive":"compact_six"}})
    records,eff = [],[]
    for name,all_rows in rows.items():
        for t in sorted({t for t,s in all_rows}):
            a,b = [all_rows[t,s] for s in audit.SEEDS]
            row = match.pair(a,b)
            row["model"] = name
            for k in ("logloss","single","auc","brier"):
                row[k] = (a[k]+b[k])/2
            row["retention"] = float(np.mean([a["keep"],b["keep"]]))
            records.append(row)
        part = pd.DataFrame([dict(row,model="tail") for row in records if row["model"]==name])
        effect = match.bounds(pd.concat([part,controls],ignore_index=True))
        effect["competitor"] = effect.competitor.replace({"compact_six":"adaptive"})
        eff.append(effect.assign(model=name))
    tasks = pd.DataFrame(records)
    means = tasks.groupby("model",as_index=False)[["logloss","single","auc","brier","fraction90",
                       "top3","mask_win","exact_fraction90","exact_top3","exact_mask_win","retention"]].mean()
    return dict(tasks=tasks,means=means,effects=pd.concat(eff,ignore_index=True))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
