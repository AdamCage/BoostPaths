"""203. First prospective evaluation of the aligned variant, with CPU-calibrated controls."""
from importlib import import_module
import json
from pathlib import Path

import numpy as np
from research.cpu202 import bench
from research.cpu202 import run as pilot

source,seal,suite = bench.source,bench.seal,bench.lock.suite
OUT = Path("results/203")
CACHE = Path("outputs/fresh203/prepared")


def prepare(module,t):
    x,y,z,target,a,b,g = module.load(t)
    perm = np.random.default_rng(203031).permutation(len(target))
    data = tuple(map(np.ascontiguousarray,(x,y,z[perm],target[perm],np.sort(a),np.sort(b),g)))
    info = suite.metadata(t,data)
    if not (700<=len(y)+len(target)<=20000 and 5<=info["groups"]<=48 and
            info["features"]<=96 and len(z)>=32 and np.array_equal(np.unique(g),np.arange(info["groups"]))):
        raise ValueError(f"{t} outside the registered range")
    ids = np.unique(np.vstack((x,z)),axis=0,return_inverse=True)[1].reshape(-1)
    if np.isin(ids[a],ids[b]).any() or np.isin(ids[:len(y)],ids[len(y):]).any():
        raise ValueError(f"{t} profile leakage")
    train = {str(s):bench.design(data,t,s)[1] for s in seal.SEEDS}
    CACHE.mkdir(parents=True,exist_ok=True)
    np.savez(CACHE/f"{t}.npz",*data)
    return info,train


def signature():
    if pilot.signature()!=json.loads((pilot.OUT/"protocol.json").read_bytes()):
        raise ValueError("202 changed")
    data,train,panels = {},{},{}
    for panel in seal.GROUPS:
        module = import_module("research.fresh203."+panel)
        panels[panel] = list(module.TASKS)
        if len(panels[panel])<2:
            raise ValueError(panel)
        for t in panels[panel]:
            if t in data or not t.replace("-","").replace("_","").isalnum():
                raise ValueError("Invalid source identity")
            data[t],train[t] = prepare(module,t)
    if len({v["data_hash"] for v in data.values()})!=len(data):
        raise ValueError("Duplicated data")
    files = ("research/fresh203/run.py","research/fresh203/plan.md","results/202/protocol.json",
             "results/202/runs.jsonl",*(f"research/fresh203/{p}{s}" for p in seal.GROUPS
                                       for s in (".py","_plan.md",".md")))
    order = sorted(data,key=lambda t:-data[t]["features"]*data[t]["n_train"])
    return dict(order=order,seeds=list(seal.SEEDS),panels=dict(all=list(data),**panels),
                cap=seal.CAP,data=data,train=train,files={p:source.hash_file(p) for p in files})


def load(t):
    with np.load(CACHE/f"{t}.npz",allow_pickle=False) as f:
        data = tuple(f["arr_"+str(i)] for i in range(7))
    meta = json.loads((OUT/"protocol.json").read_bytes())["data"][t]
    if suite.metadata(t,data)!=meta:
        raise ValueError("Changed cache")
    return data,meta


def jobs():
    return bench.jobs(OUT)


def fit(job):
    t = job[0]
    data,meta = load(t)
    row = bench.fit(job,data,meta,seal.CAP)
    if suite.metadata(t,data)!=meta:
        raise ValueError("Input changed")
    return row


def tables(rows):
    return bench.tables(rows,OUT)


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
