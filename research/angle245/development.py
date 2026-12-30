"""Supplementary paired precision analysis. Only refit already selected models."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from research.angle245 import run, paired, decisions as d
from research.canopy243 import paired as previous

MEMBERS = ("angle",*paired.RIVALS)
KEYS = [(t,s,m) for t,s in d.CASES if t in d.TASKS for m in MEMBERS]
SUMMARY = d.OUT/"development.csv"
RECORD = d.OUT/"development.json"
PICKS = {tuple(p["key"][:3]):tuple(p["key"]) for p in json.loads(d.LOCK.read_bytes())["decisions"]}


def refit(key):
    task,s,method = key
    run.branch.warm()
    pool,meta = run.inputs()
    pack,observed = run.c.search.inputs(task,s)
    if observed!=meta[task,s]:
        raise ValueError("Mismatched data")
    trial = pool[PICKS[key]]["trial"]
    model,_,ns = run.refit(method,trial,pack)
    raw = model.decision_function(pack[2])
    metrics = run.c.old.metrics(raw,pack[3])
    if method in d.OWN:
        metrics["structure_hash"] = run.c.source.digest(model.rules_,model.values_,*model.thresholds_)
    p = np.clip(expit(raw),1.e-15,1.-1.e-15)
    loss = -np.where(pack[3],np.log(p),np.log1p(-p))
    if loss.mean()!=metrics["logloss"]:
        raise ValueError("Loss mismatch")
    return loss,dict(key=list(PICKS[key]),ns=ns,**metrics)


def summarize(losses):
    rows = []
    for t,block in zip(d.TASKS,("profile","row","neighborhood"),strict=True):
        pack,_ = run.c.search.inputs(t,243011)
        groups = previous._clusters(t,pack[2],pack[3])
        for rival in paired.RIVALS:
            diff = sum(losses[t,s,"angle"]-losses[t,s,rival] for s in (243011,243029))/2
            rows.append(paired._contrast(t,block,rival,diff,groups))
    return paired.encode(rows)


def compute(args):
    d.verify(run.signature())
    if not 1<=args.workers<=28:
        raise ValueError("Invalid worker count")
    losses,checks = {},{}
    # Optional scheduling switch for a concurrent training replay. It affects
    # only how many fits run in parallel. Each fit uses one thread throughout.
    def limit():
        if not args.share:
            return args.workers
        log = Path("outputs/angle245/branch--replay.log")
        if log.exists() and len(log.read_bytes().splitlines())>=125:
            return args.workers
        return min(2,args.workers)
    order = ("catboost","angle","flat","canopy","jump","xgboost","lightgbm")
    queue = sorted(KEYS,key=lambda k:(d.TASKS.index(k[0]),order.index(k[2]),k[1]))
    with ProcessPoolExecutor(args.workers) as pool:
        running = {}
        while queue or running:
            while queue and len(running)<limit():
                k = queue.pop(0)
                running[pool.submit(refit,k)] = k
            done,_ = wait(running,timeout=30,return_when=FIRST_COMPLETED)
            for future in done:
                k = running.pop(future)
                losses[k],checks[k] = future.result()
                print(len(checks),*k,"CPU",round(checks[k]["ns"]/1.e9,2),flush=True)
    d.verify(run.signature())
    return summarize(losses),[checks[k] for k in KEYS]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=5)
    cli.add_argument("--share",action="store_true",help="Limit CPU while branch replay is active")
    cli.add_argument("--build",action="store_true",help="First execution")
    args = cli.parse_args()
    if args.build and (RECORD.exists() or SUMMARY.exists()):
        raise FileExistsError("Remove --build to compare")
    blob,rows = compute(args)
    if args.build:
        with RECORD.open("xb") as f:
            f.write(d.encode(rows))
        with SUMMARY.open("xb") as f:
            f.write(blob)
    recorded = json.loads(RECORD.read_bytes())
    essential = lambda data:[{k:v for k,v in r.items() if k!="ns"} for r in data]
    if essential(recorded)!=essential(rows) or blob!=SUMMARY.read_bytes():
        raise ValueError("Paired replay mismatch")
    print("Paired precision",len(rows),"refits,",len(blob.splitlines())-1,"comparisons")
