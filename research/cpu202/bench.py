"""Paired CPU experiments. Hold each test set apart until all training decisions are final."""
import json
from pathlib import Path
import time
from unittest.mock import patch

from research.seal201 import locked
from research.suite169 import check as independent
from . import search
import numpy as np
import pandas as pd

seal = search.seal
lock,source,LIBS = seal.old,seal.source,seal.LIBS
MODELS = ("aligned",*LIBS)
METRICS = ("logloss","brier","auc","fraction90","top3","mask_win","cpu","paths","predict","explain")
FILES = ("research/seal201/locked.py","research/cpu202/search.py","research/cpu202/bench.py",
         "results/201/protocol.json","research/hybrid071/baselines.py","research/sparse072/controls.py",
         "research/search083/run.py","research/external161/run.py","research/matched164/run.py",
         "research/validation078/bench.py","research/suite169/check.py")


def design(data,t,s):
    reduced,ix = lock.old.drop.perturb(data,t,s)
    tr,val = reduced[4:6]
    if any(len(np.unique(reduced[1][idx]))!=2 for idx in (tr,val)):
        raise ValueError(f"{t} missing class after perturbation")
    return reduced,dict(training_hash=source.digest(ix,tr,val),retained=len(ix))


def jobs(out):
    cfg = json.loads((out/"protocol.json").read_bytes())
    journal = out/"runs.jsonl"
    counts = {}
    if journal.exists():
        for r in map(json.loads,journal.read_bytes().splitlines()):
            counts[r["task"],r["seed"]] = {m:len(r["search"][m]["trials"]) for m in LIBS}
    return [(t,s,counts.get((t,s))) for t in cfg["order"] for s in cfg["seeds"]]


def strip(r):
    timer = {k:r.pop(k) for k in ("cpu","predict","explain")}
    return r,timer


def fit(job,data,meta,cap,*,check_prefix=False):
    task,seed,counts = job
    reduced,ident = design(data,task,seed)
    x,y,_,_,tr,val,groups = reduced
    search.warm()
    start = time.process_time_ns()
    model = seal.candidate(seed,cap).fit(x,y,groups=groups,validation_indices=val)
    elapsed = time.process_time_ns()-start
    own = dict(**lock.base.info(model),path_losses=model.validation_loss_.tolist(),
               slack=model.slack_,cutoff=model.threshold_,gates=model.pruning_stats_.tolist(),
               drift=model.mean_drift_,shift=model.rms_shift_,aligned=model.aligned_counts_.tolist(),
               structure=lock.base.structure(model))
    ledger,clock,controls = {},{},{}
    for lib in LIBS:
        fixed,tuned,log,timing = search.search(lib,seed,reduced,cap,elapsed,
                                             None if counts is None else counts[lib])
        ledger[lib],clock[lib] = log,timing
        controls[lib] = dict(fixed=fixed,tuned=tuned)
    # No test predictions or labels participate in search. Both conditions use the same test game.
    times = dict(target_ns=elapsed,ledger=clock,rows={})
    records = {}

    def record(name,m,stats,ns):
        r = lock.base.record(data,meta,seal.SEEDS,(task,seed,name),m,dict(**ident,**stats),ns/1.e9)
        lock.old.old.check_record(r,(task,seed,name),dict(**ident,**meta),cap)
        return strip(r)

    records["aligned"],times["rows"]["aligned"] = record("aligned",model,own,elapsed)
    for lib in LIBS:
        for phase in ("fixed","tuned"):
            m,v = controls[lib][phase]
            key = phase+"_"+lib
            ns = clock[lib]["fixed_ns" if phase=="fixed" else "full_ns"]
            records[key],times["rows"][key] = record(lib,m,v,ns)
            if check_prefix and phase=="fixed":
                with patch.object(lock.old,"CAP",cap):
                    other,info = lock.old.library(lib,seed,reduced,v["slack"])
                if (any(v[k]!=info[k] for k in ("rounds","evaluated","curves_hash","weights","path_losses","stages"))
                        or source.digest(other.decision_function(data[2]))!=records[key]["attribution"]["raw_hash"]):
                    raise ValueError(("Changed 194 prefix",task,lib))
    return dict(task=task,seed=seed,records=records,search=ledger,cpu=times,prefix_checked=check_prefix)


def key(phase,m):
    return m if m=="aligned" else phase+"_"+m


def restore(group,phase,m):
    k = key(phase,m)
    return dict(**group["records"][k],**group["cpu"]["rows"][k])


def audit(group,cap,meta,check_prefix):
    t,s = group["task"],group["seed"]
    target = group["cpu"]["target_ns"]
    if (target<=0 or group["prefix_checked"]!=check_prefix or len(group["records"])!=7 or
            set(group["search"])!=set(LIBS)):
        raise ValueError("Invalid training ledger")
    for lib in LIBS:
        log,clock = group["search"][lib],group["cpu"]["ledger"][lib]
        trials,c = log["trials"],clock["clock"]
        floor = 6+int(bool(log["blocks"]))
        if not floor<=len(trials)<=search.MAX_TRIALS or len(trials)!=len(c):
            raise ValueError((lib,"incomplete search"))
        for j,r in enumerate(trials):
            available = bool(log["blocks"])
            if ((r["params"],r["native"])!=search.proposal(lib,meta["retained"]-meta["n_valid"],s,j,available)
                    or not 1<=r["rounds"]<=r["evaluated"]<=cap or not 0<=r["loss"]<np.inf):
                raise ValueError((lib,"search settings"))
            if j+1>=floor:
                ix = search.best_six(trials[:j+1])
                cost = search.budget(c[:j+1],ix)
                if (j+1<len(trials) and cost>=target or j+1==len(trials) and
                    (cost!=clock["cost_ns"] or cost<target and j+1<search.MAX_TRIALS)):
                    raise ValueError((lib,"stop rule"))
    for phase in ("fixed","tuned"):
        for m in MODELS:
            r = restore(group,phase,m)
            lock.old.old.check_record(r,(t,s,m),meta,cap)
            if not np.array_equal(lock.suite.entropy_weights(r["path_losses"],r["slack"]),r["weights"]):
                raise ValueError((t,s,m,"path weights"))
            if m in LIBS:
                trials = group["search"][m]["trials"]
                chosen = list(range(6)) if phase=="fixed" else search.best_six(trials)
                if (r["indices"]!=chosen or r["path_losses"]!=[trials[j]["loss"] for j in chosen]
                        or r["rounds"]!=[trials[j]["rounds"] for j in chosen]):
                    raise ValueError((m,"not validation winners"))


def tables(rows,config,*,check_prefix=False):
    cfg = json.loads((config/"protocol.json").read_bytes())
    jobs,details = {},[]
    for r in rows:
        t,s = r["task"],r["seed"]
        meta = {**cfg["data"][t],**cfg["train"][t][str(s)]}
        audit(r,cfg["cap"],meta,check_prefix)
        if (t,s) in jobs:
            raise ValueError("Duplicate training unit")
        jobs[t,s] = r
        for lib in LIBS:
            search_info = r["search"][lib]
            a = search_info["trials"]
            tc = r["cpu"]["ledger"][lib]
            target = r["cpu"]["target_ns"]
            decision = r["records"]["tuned_"+lib]
            selected = decision["indices"]
            details.append(dict(task=t,seed=s,model=lib,trials=len(a),native_fields=len(search_info["blocks"]),
                                native_trials=sum(j["native"] for j in a),
                                native_selected=sum(a[j]["native"] for j in selected),
                                novel=sum(j>=6 for j in selected),budget=target/1.e9,counted=tc["cost_ns"]/1.e9,
                                ratio=tc["cost_ns"]/target,met=tc["cost_ns"]>=target,
                                actual=tc["full_ns"]/1.e9,fixed=tc["fixed_ns"]/1.e9))
    points,means,effects = [],[],[]
    for phase in ("fixed","tuned"):
        values = []
        for t in cfg["order"]:
            for m in MODELS:
                pair = [restore(jobs[t,s],phase,m) for s in cfg["seeds"]]
                view = independent._pair(*pair)
                values.append(dict(task=t,model=m,**{k:view[k] for k in METRICS}))
        df = pd.DataFrame(values)
        df["rank"] = df.groupby("task").logloss.rank()
        points.append(df.assign(phase=phase))
        for name,panel in cfg["panels"].items():
            subset = df[df.task.isin(panel)]
            means.append(subset.groupby("model",as_index=False).mean(numeric_only=True).assign(panel=name,phase=phase))
            effects.extend(dict(**row,phase=phase) for row in lock.base.effects(
                subset,name,[("aligned",m) for m in LIBS]))
    return dict(tasks=pd.concat(points,ignore_index=True),means=pd.concat(means,ignore_index=True),
                effects=pd.DataFrame(effects),budget=pd.DataFrame(details))
