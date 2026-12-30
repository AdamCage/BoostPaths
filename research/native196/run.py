"""196. Native CatBoost on exactly the information in grouped one-hot fields of 194."""
import json
from pathlib import Path
import time
from unittest.mock import patch

from research.wide194 import run as field
import numpy as np
import pandas as pd

lock,source = field.lock,field.source
OUT = Path("results/196")


def block_map(x,g):
    """Use only the inner training rows to recognize one-hot fields."""
    blocks = []
    for group in np.unique(g):
        cols = np.flatnonzero(g==group)
        z = x[:,cols]
        if len(cols)>1 and np.isin(z,[0.,1.]).all() and np.all(z.sum(axis=1)<=1.):
            blocks.append(cols.tolist())
    return blocks


def encode(x,blocks):
    """An all-zero vector is a separate level. Numeric subfields pass through."""
    heads = {block[0]:block for block in blocks}
    skip = {i for block in blocks for i in block[1:]}
    cats,cols = [],[]
    for i in range(x.shape[1]):
        if i in skip:
            continue
        if i in heads:
            z = x[:,heads[i]]
            if not np.isin(z,[0.,1.]).all() or np.any(z.sum(axis=1)>1.):
                raise ValueError("Non one-hot value")
            cats.append(len(cols))
            cols.append(np.where(z.sum(axis=1),1+np.argmax(z,axis=1),0))
        else:
            cols.append(x[:,i])
    return np.ascontiguousarray(np.column_stack(cols),dtype=np.float64),cats


def frame(x,cats):
    return pd.DataFrame({str(i):v.astype(np.int32) if i in cats else v
                         for i,v in enumerate(x.T)})


def signature():
    lock.verify()
    cfg = json.loads((field.OUT/"protocol.json").read_bytes())
    blocks = {}
    for task in cfg["order"]:
        (x,y,test,yt,tr,val,g),meta = field.load(task)
        found = block_map(x[tr],g)
        if found:
            blocks[task] = found
    files = ("research/native196/run.py","research/native196/plan.md","results/194/protocol.json")
    return dict(order=list(blocks),blocks=blocks,seeds=cfg["seeds"],
                files={p:source.hash_file(p) for p in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t,s,"catboost") for t in panel["order"] for s in lock.SEEDS]


class Native:
    def __init__(self,m,blocks):
        self.m = m
        self.blocks = blocks

    def decision_function(self,x):
        return self.m.decision_function(frame(*encode(x,self.blocks)))


def fit(job):
    t,seed,m = job
    data,meta = field.load(t)
    reduced,ix = lock.old.drop.perturb(data,t,seed)
    x,y,test,yt,tr,val,g = reduced
    blocks = json.loads((OUT/"protocol.json").read_bytes())["blocks"][t]
    if blocks!=block_map(x[tr],g):
        raise ValueError("Changed field eligibility in perturbation")
    slack = max(.0005,1.5/len(val))
    backend = lock.old.old.bench.baselines
    train = backend._train
    lock.warm(m)
    start = time.process_time()
    z,cats = encode(x,blocks)

    def convert(library,settings,x,y,rounds,valid=None):
        d = frame(x,cats)
        va = None if valid is None else (frame(valid[0],cats),valid[1])
        return train(library,dict(settings,cat_features=cats),d,y,rounds,va)

    with patch.object(backend,"_train",convert):
        model,stats = lock.old.library(m,seed,(z,y,None,None,tr,val,g),slack)
    cpu = time.process_time()-start
    stats.update(retained=len(x),slack=slack,training_hash=source.digest(ix,tr,val),
                 width=z.shape[1],categories=len(cats))
    r = lock.base.record(data,meta,lock.SEEDS,job,Native(model,blocks),stats,cpu)
    lock.check(job,r,meta)
    return r


def tables(rows):
    cfg = json.loads((field.OUT/"protocol.json").read_bytes())
    records = {}
    for key,r in zip(jobs(),rows,strict=True):
        t,s,m = key
        lock.check(key,r,dict(**cfg["data"][t],**cfg["train"][t][str(s)]))
        records[key] = r
    panel = json.loads((OUT/"protocol.json").read_bytes())
    points = []
    for t in panel["order"]:
        group = [records[t,s,"catboost"] for s in lock.SEEDS]
        v = lock.base.combine(group)
        v.update(model="native",categories=group[0]["categories"],width=group[0]["width"])
        points.append(v)
    df = pd.DataFrame(points)
    return dict(tasks=df,means=df.groupby("model",as_index=False).mean(numeric_only=True))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
