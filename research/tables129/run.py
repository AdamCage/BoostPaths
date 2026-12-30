"""Evaluate the frozen adaptive ensemble and collect explanation records on known designs."""
from functools import lru_cache
from hashlib import sha256
import gzip
import json
from pathlib import Path
import time

from research.blend128 import run as selection
from research.external101 import run as match
from boostpaths.adaptive_table import AdaptiveTableBoost
import numpy as np
import pandas as pd

OUT = Path("results/129")
source,panels = selection.source,selection.PANELS
digest = source.digest
LIBS = match.LIBS
CONTROLS = ("paired","compact_six",*LIBS)


def selected():
    spec = AdaptiveTableBoost().get_params()
    names = [name for name in selection.ARMS if selection.candidate(name,0).get_params()==spec]
    if len(names)!=1:
        raise ValueError(f"Expected one selected configuration, found {names}")
    return names[0]


@lru_cache(maxsize=1)
def history():
    refs = {}
    for p,module in panels.items():
        with gzip.open(module.ROOT/"runs.jsonl.gz","rt") as file:
            for r in map(json.loads,file):
                name = "paired" if r["model"]=="joint" else r["model"]
                if name in CONTROLS:
                    refs[p,r["task"],r["seed"],name] = r
    for r in map(json.loads,Path("results/117/runs.jsonl").read_bytes().splitlines()):
        if r["panel"]==100 and r["model"]=="joint":
            refs[100,r["task"],r["seed"],"paired"] = r
    prior = list(map(json.loads,Path("results/128/runs.jsonl").read_bytes().splitlines()))
    name = selected()
    picked = {(r["panel"],r["task"]):next(f for f in r["fits"] if f["model"]==name) for r in prior}
    if len(refs)!=750 or len(picked)!=50:
        raise ValueError("Missing controls or selection data")
    return refs,picked


def jobs():
    return [(p,t,s) for p,t in selection.jobs() for s in (0,3,1,2)]


def signature():
    files = ("research/tables129/plan.md","research/tables129/run.py","src/boostpaths/adaptive_table.py",
             "research/external101/run.py","research/explain079/attribution.py","research/compact087/run.py",
             "results/128/protocol.json","results/128/runs.jsonl")
    return dict(model=AdaptiveTableBoost().get_params(),selected=selected(),prior=selection.signature(),
                files={p:source.hash_file(p) for p in files})


def fit(job):
    panel,task,slot = job
    module = panels[panel]
    outer = module.SEEDS[0 if slot==3 else slot]
    seed = module.SEEDS[0]+slot
    ref = history()[0][panel,task,outer,"compact_six"]
    meta,data,_ = module.prepare(task,outer,bool(ref["categorical"]))
    if any(meta[q]!=ref[q] for q in module.IDENTITY):
        raise ValueError("Changed inputs")
    x,y,test,yt,tr,val,groups,_ = data
    if slot==3:
        tr,val = module.previous.split(x,y,seed)
    t0 = time.process_time()
    model = AdaptiveTableBoost(random_state=seed).fit(x,y,validation_indices=val)
    cpu = time.process_time()-t0
    start = time.perf_counter()
    raw = model.decision_function(test)
    predict = time.perf_counter()-start
    explain = (match.collect(task,match.SEEDS[int(slot==3)],"tail",model,x,y,test,groups)
               if slot in (0,3) else None)
    if explain is not None and digest(raw)!=explain["raw_hash"]:
        raise ValueError("Wrong logits")
    third = model.estimators_[2]
    n_multi = sum(int((r.kind>1).sum()) for r in third.estimators_)
    z3 = third.decision_function(test)
    w = float(model.weights_[2])
    if w<1.-1e-10:
        difference = (z3-raw)*w/(1.-w)
        shift = float(abs(difference).mean())
        leave_out = module.previous.metrics(raw-difference,yt)["logloss"]
    else:
        shift = leave_out = None
    return dict(panel=panel,task=task,slot=slot,seed=seed,features=x.shape[1],n_train=len(x),
                n_test=len(test),n_inner=len(tr),n_valid=len(val),cpu=cpu,predict=predict,
                data_hash=meta["data_hash"],groups_hash=meta["groups_hash"],split_hash=digest(tr,val),
                raw_hash=digest(raw),curves_hash=digest(*model.validation_curves_),
                conditional_hash=digest(*model.conditional_),
                explain_hash=sha256(source.encode(explain)).hexdigest(),
                evaluated=list(map(len,model.validation_curves_)),weights=model.weights_.tolist(),
                rounds=model.rounds_.tolist(),explain=explain,weight3=w,multi=n_multi,
                paired=int(sum(r.paired for r in third.estimators_)),shift=shift,leave_out=leave_out,
                **module.previous.metrics(raw,yt))


def tables(rows):
    if [(r["panel"],r["task"],r["slot"]) for r in rows]!=jobs():
        raise ValueError("Invalid run coverage")
    refs,prior = history()
    fits,base = [],[]
    for r in rows:
        p,t,slot = r["panel"],r["task"],r["slot"]
        if slot==0:
            old = prior[p,t]
            if any(old[f]!=r[f] for f in ("raw_hash","pred_hash","curves_hash","rounds","weights",
                                          "conditional_hash")):
                raise ValueError(f"Shared fit does not match public class on {t}")
        if (r["explain_hash"]!=sha256(source.encode(r["explain"])).hexdigest() or
                len(r["weights"])!=6 or min(r["weights"])<0 or abs(sum(r["weights"])-1)>1e-10 or
                len(r["rounds"])!=6 or any(not 1<=n<=m<=768 for n,m in
                zip(r["rounds"],r["evaluated"],strict=True)) or
                (r["explain"] is not None)!=(slot in (0,3))):
            raise ValueError("Invalid fitted model")
        if slot==3:
            continue
        fits.append({k:v for k,v in r.items() if k not in ("weights","rounds","evaluated","explain")})
        for name,c in [("adaptive",r)]+[(m,refs[p,t,r["seed"],m]) for m in CONTROLS]:
            if any(r[k]!=c[k] for k in ("data_hash","split_hash","n_train","n_test")):
                raise ValueError("Mismatched paired data")
            base.append(dict(panel=p,task=t,model=name,**{f:c[f] for f in ("logloss","auc","brier","cpu")}))
    tasks = pd.DataFrame(base).groupby(["panel","task","model"],as_index=False).mean()
    tasks["rank"] = tasks.groupby(["panel","task"]).logloss.rank()
    means = tasks.drop(columns=["panel","task"]).groupby("model",as_index=False).mean().sort_values("logloss")
    effects = []
    for key in ("both",100,118):
        rows = tasks if key=="both" else tasks[tasks.panel==key]
        rows = rows.assign(label=rows.panel.astype(str)+"/"+rows.task)
        scores = rows.pivot(index="label",columns="model",values="logloss")
        for name in CONTROLS:
            comp = panels[100].previous.paired(scores.adaptive,scores[name],1-.05/5)
            effects.append(dict(panel=key,reference=name,**comp))
    return dict(fits=pd.DataFrame(fits),tasks=tasks,means=means,effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
