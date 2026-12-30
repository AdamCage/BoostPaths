"""187. Do node-local multivariate predicates help the strongly regularized model?"""
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

from boostpaths import subtree
from research.uniform185 import run as uniform
import numpy as np
import pandas as pd


source, lock = uniform.source, uniform.lock
OUT = Path("results/187")
MODES = ("uniform","axis","shared")


def signature():
    cfg = uniform.signature()
    if cfg != json.loads((uniform.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed inputs")
    files = ("research/geometry187/run.py", "research/geometry187/plan.md",
             "results/185/protocol.json", "results/185/runs.jsonl")
    return dict(order=cfg["order"], modes=list(MODES), params=cfg["params"],
                files={f:source.hash_file(f) for f in files})


@lru_cache(maxsize=1)
def refs():
    data = {(t,s,o):r for (t,s,o,m),r in uniform.prior().items()
            if m=="adaptive" and r["schedule"]=="half"}
    for r in map(json.loads,(uniform.OUT/"runs.jsonl").read_bytes().splitlines()):
        data[r["task"],r["seed"],r.get("outer",0)] = r
    return data


def jobs():
    panel = refs()
    order = sorted(panel, key=lambda key:-panel[key]["retained"]*panel[key]["features"])
    return [(*key,m) for key in order for m in MODES[1:]]


def check(key, r, ref):
    t,s,o,m = key
    meta = {k:ref[k] for k in ("data_hash","design_hash","groups_hash","training_hash","retained","split_hash",
                               "groups","features","n","eligible","n_valid","n_train","n_test","slack","cutoff")}
    lock.tune.p.check((t,s,m),r,meta)
    stat = r["structure"]
    if (r.get("outer",0)!=o or r["schedule"]!="half" or abs(r["drift"]) > 1e-10
            or not np.array_equal(lock.suite.entropy_weights(r["path_losses"],r["slack"]),r["weights"])
            or m == "axis" and any(v["joint"] for v in stat["paths"])
            or m == "shared" and any(v["uses_two"] for v in stat["paths"])
            or m == "axis" and any(r[k][j] != ref[k][j] for j in (0,2,4)
                                   for k in ("rounds","evaluated","path_losses","gates"))):
        raise ValueError("Invalid ablation")


def fit(job):
    t,s,o,m = job
    lock.warm("adaptive")
    original, grow = subtree.dictionary, subtree.kernel.grow

    def axis(cols, sizes, seed, geometry):
        return original(cols,sizes,seed,"axis")

    def single(probes,sizes,tests,masks,cap,grad,hess,fanout,ridge,penalty,pooled,nominal,second,charge):
        return grow(probes,sizes,tests,masks,cap,grad,hess,fanout,ridge,penalty,pooled,nominal,False,charge)

    context = patch.object(subtree,"dictionary",axis) if m=="axis" else patch.object(subtree.kernel,"grow",single)
    with context:
        r = uniform.fit((t,s,o))
    r["model"] = r["attribution"]["method"] = m
    check(job,r,refs()[t,s,o])
    return r


def tables(rows):
    records = {(*k,"uniform"):dict(r,model="uniform",attribution=dict(r["attribution"],method="uniform"))
               for k,r in refs().items()}
    for key,r in zip(jobs(),rows,strict=True):
        check(key,r,refs()[key[:3]])
        records[key] = r
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    allpoints = []
    for tag,order in cfg["order"].items():
        for t in order:
            for o in (uniform.small.exp.OUTERS if tag=="small" else [0]):
                seeds = uniform.small.exp.slots(o) if o else lock.SEEDS
                for m in MODES:
                    pair = [records[t,s,o,m] for s in seeds]
                    v = lock.base.combine(pair)
                    v.update(outer=o,panel=tag)
                    for k in ("continued","joint","uses_two"):
                        v[k] = np.mean([r["structure"][k] for r in pair])
                    allpoints.append(v)
    splits = pd.DataFrame(allpoints)
    tasks = splits.drop(columns="outer").groupby(["panel","task","model"],as_index=False).mean(numeric_only=True)
    tasks["rank"] = tasks.groupby(["panel","task"]).logloss.rank()
    means, effects = [], []
    for name in ("field","small","all"):
        view = tasks if name == "all" else tasks[tasks.panel == name]
        means.append(view.groupby("model",as_index=False).mean(numeric_only=True).assign(panel=name))
        effects.extend(lock.base.effects(view,name,[("uniform",m) for m in MODES[1:]]))
    return dict(tasks=tasks,splits=splits,means=pd.concat(means,ignore_index=True),effects=pd.DataFrame(effects))


if __name__ == "__main__":
    source.run(OUT,signature,jobs,fit,tables)
