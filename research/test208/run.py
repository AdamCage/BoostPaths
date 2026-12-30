"""208. Single preselected growth policy on the development sources of 200."""
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from research.real200 import run as old
from research.branch207 import run as fresh
from boostpaths.grown_routes import GrowingRouteBoost

OUT = Path("results/208")
source,lock = old.source,old.lock
MODELS = ("hybrid",*old.MODELS)


def signature():
    if old.signature()!=json.loads((old.OUT/"protocol.json").read_bytes()) or (
            fresh.signature()!=json.loads((fresh.OUT/"protocol.json").read_bytes())):
        raise ValueError("Old signatures changed")
    files = ("research/test208/plan.md","research/test208/run.py","results/200/protocol.json",
             "results/200/runs.jsonl","results/200/tasks.csv","results/207/protocol.json",
             *(f"src/boostpaths/grown_routes/{m}.py" for m in ("__init__","search","model")))
    return dict(order=old.signature()["order"],models=list(MODELS),
                files={p:source.hash_file(p) for p in files})


def jobs():
    return [(t,s,o,"hybrid") for t,s,o,_ in old.jobs()]


@lru_cache(maxsize=1)
def warm():
    old.warm()
    fresh.warm("hybrid")


def fit(job):
    t,s,o,name = job
    warm()
    model = GrowingRouteBoost(random_state=s,alignment=name)
    if o==-1:
        data,meta = old.field.load(t)
        key = (t,s,"evidence")
        with patch.object(lock,"method",lambda *a,**kw:model):
            row = lock.measure(key,data,meta)
        lock.check(key,row,meta)
        row["model"] = row["attribution"]["method"] = name
    else:
        row = old.pilot.measure(job,model)
    row["aligned"] = model.aligned_counts_.tolist()
    return row


def tables(rows):
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    ref = {(r["task"],r["seed"]):r for r in map(json.loads,(old.OUT/"runs.jsonl").read_bytes().splitlines())}
    pairs = {}
    controls = pd.read_csv(old.OUT/"tasks.csv")[[*old.FIELDS,"modified"]].to_dict("records")
    for (t,s,o,m),r in zip(jobs(),rows,strict=True):
        a = ref[t,s]
        if (r["task"],r["seed"],r["model"])!=(t,s,m) or any(
                a[k]!=r[k] for k in ("data_hash","design_hash","training_hash","split_hash","slack")):
            raise ValueError(("Unpaired fit",t,s))
        if any(a[k][i]!=r[k][i] for k in ("rounds","path_losses","evaluated","gates") for i in (0,2,3,4)):
            raise ValueError(("Unchanged paths",t,s))
        pairs.setdefault(t,[]).append(r)
    for t,pair in pairs.items():
        v = lock.base.combine(pair)
        controls.append(dict(**{k:v[k] for k in old.FIELDS},modified=np.mean([sum(r["aligned"]) for r in pair])))
    panel = {t:name for name,tasks in cfg["order"].items() for t in tasks}
    df = pd.DataFrame(controls)
    df["panel"] = df.task.map(panel)
    if len(df)!=498 or df.duplicated(["task","model"]).any() or df.panel.isna().any():
        raise ValueError("208 panel")
    df["rank"] = df.groupby("task").logloss.rank()
    means,effects = [],[]
    for name in (*cfg["order"],"all"):
        view = df if name=="all" else df[df.panel==name]
        means.append(view.groupby("model",as_index=False).mean(numeric_only=True).assign(panel=name))
        effects.extend(lock.base.effects(view,name,[("hybrid",m) for m in MODELS[1:]]))
    return dict(tasks=df,means=pd.concat(means,ignore_index=True),effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
