"""200. Paired transfer of adaptive threshold alignment to all 83 known sources."""
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

from research.wide194 import run as field
from research.align198 import run as aligned
import numpy as np
import pandas as pd

lock,source = field.lock,field.source
pilot = lock.selection.pilot
OUT = Path("results/200")
MODELS = ("aligned","shared",*lock.old.LIBS)
FIELDS = ("task","model","logloss","auc","brier","cpu","fraction90","top3","mask_win")


def signature():
    if aligned.signature()!=json.loads((aligned.OUT/"protocol.json").read_bytes()):
        raise ValueError("198 signature")
    panels = dict(**json.loads((lock.selection.OUT/"protocol.json").read_bytes())["order"],
                  wide=json.loads((field.OUT/"protocol.json").read_bytes())["order"])
    tasks = sum(panels.values(),[])
    if len(tasks)!=83 or len(set(tasks))!=len(tasks):
        raise ValueError("Expected 83 different sources")
    files = ("research/real200/plan.md","research/real200/run.py","results/198/protocol.json",
             "results/194/runs.jsonl","results/194/tasks.csv","results/192/runs.jsonl",
             "results/192/tasks.csv","results/194/protocol.json")
    return dict(order=panels,models=list(MODELS),files={p:source.hash_file(p) for p in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())["order"]
    return [(t,s,-1,"aligned") for t in panel["wide"] for s in lock.SEEDS]+[
            (t,s,o,"aligned") for t,s,o,m in pilot.jobs() if m=="held"]


@lru_cache(maxsize=1)
def warm():
    lock.warm("evidence")
    x = np.random.default_rng(200).normal(size=(320,6))
    aligned.AlignedRouteBoost(n_estimators=1).fit(x,np.arange(320)%2)


def fit(job):
    t,s,o,name = job
    warm()
    model = aligned.AlignedRouteBoost(random_state=s)
    if o==-1:
        data,meta = field.load(t)
        key = (t,s,"evidence")
        with patch.object(lock,"method",lambda *a,**kw:model):
            row = lock.measure(key,data,meta)
        lock.check(key,row,meta)
        row["model"] = row["attribution"]["method"] = name
    else:
        row = pilot.measure(job,model)
    row["aligned"] = model.aligned_counts_.tolist()
    return row


def tables(rows):
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    ref = {}
    controls = []
    for path,kind in ((field.OUT,"evidence"),(lock.selection.OUT,"shared")):
        for r in map(json.loads,(path/"runs.jsonl").read_bytes().splitlines()):
            if r["model"]==kind:
                ref[r["task"],r["seed"]] = r
        for r in pd.read_csv(path/"tasks.csv").to_dict("records"):
            if r["model"]==kind:
                r["model"] = "shared"
            if r["model"] in MODELS[1:]:
                controls.append({k:r[k] for k in FIELDS})
    pairs = {}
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
        controls.append(dict(**{k:v[k] for k in FIELDS},modified=np.mean([sum(r["aligned"]) for r in pair])))
    panel = {t:name for name,tasks in cfg["order"].items() for t in tasks}
    df = pd.DataFrame(controls)
    df["panel"] = df.task.map(panel)
    if len(df)!=415 or df.duplicated(["task","model"]).any() or df.panel.isna().any():
        raise ValueError("Wrong task count")
    means,effects = [],[]
    for name in (*cfg["order"],"all"):
        view = df if name=="all" else df[df.panel==name]
        means.append(view.groupby("model",as_index=False).mean(numeric_only=True).assign(panel=name))
        effects.extend(lock.base.effects(view,name,[("aligned",m) for m in MODELS[1:]]))
    return dict(tasks=df,means=pd.concat(means,ignore_index=True),effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
