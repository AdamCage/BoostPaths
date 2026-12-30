"""185. Is the switch by training size necessary? Exploratory transport over both known panels."""
from functools import lru_cache
import json
from pathlib import Path
import time

from research.field182 import run as field
from research.transfer183 import run as small
from boostpaths.mixed_subtree import MixedSubtreeBoost
import numpy as np
import pandas as pd

lock = field.lock
source = lock.source
OUT = Path("results/185")
MODELS = ("uniform", *lock.MODELS)


@lru_cache(maxsize=1)
def prior():
    result = {}
    for folder in (field.OUT, small.OUT):
        for r in map(json.loads,(folder/"runs.jsonl").read_bytes().splitlines()):
            result[r["task"],r["seed"],r.get("outer",0),r["model"]] = r
    return result


def signature():
    lock.verify()
    files = ("research/uniform185/run.py", "research/uniform185/plan.md",
             *(f"results/{i}/{f}" for i in (182,183) for f in ("protocol.json","runs.jsonl")))
    return dict(order={k:json.loads((root/"protocol.json").read_bytes())["order"]
                       for k,root in (("field", field.OUT), ("small", small.OUT))},
                params=MixedSubtreeBoost(schedule="half").get_params(), models=list(MODELS),
                files={f:source.hash_file(f) for f in files})


def jobs():
    data = prior()
    return sorted([(t,s,o) for (t,s,o,m),r in data.items() if m=="adaptive" and r["schedule"]=="mixed"],
                  key=lambda k:-data[*k,"adaptive"]["retained"]*data[*k,"adaptive"]["features"])


def fit(job):
    t,s,o = job
    if o:
        x,y,test,yt,g,splits = small.prepare(t,o)
        data = reduced = x,y,test,yt,*splits[s],g
        meta = small.info(small.p.prev.registration()["splits"][t][str(o)],s)
        seeds = small.exp.slots(o)
        ix = np.arange(len(y))
    else:
        data, meta = field.load(t)
        reduced,ix = lock.drop.perturb(data,t,s)
        seeds = lock.SEEDS
    x,y,_,_,tr,val,g = reduced
    lock.warm("adaptive")
    start = time.process_time()
    m = MixedSubtreeBoost(random_state=s,schedule="half").fit(x,y,validation_indices=val,groups=g)
    cpu = time.process_time()-start
    stats = dict(**lock.base.info(m), path_losses=m.validation_loss_.tolist(), gates=m.pruning_stats_.tolist(),
                 cutoff=m.threshold_, drift=m.mean_drift_, schedule=m.schedule_, shift=m.rms_shift_,
                 retained=len(x), training_hash=source.digest(ix,tr,val), slack=m.slack_,
                 structure=lock.base.structure(m))
    return lock.base.record(data,meta,seeds,(t,s,"uniform"),m,stats,cpu)


def tables(rows):
    records = prior().copy()
    for key,r in zip(jobs(),rows,strict=True):
        t,s,o = key
        a = records[*key,"adaptive"]
        meta = {k:a[k] for k in ("data_hash","design_hash","groups_hash","training_hash","retained","split_hash",
                                 "groups","features","n","eligible","n_valid","n_train","n_test","slack","cutoff")}
        lock.tune.p.check((t,s,"uniform"),r,meta)
        if (r["schedule"] != "half" or abs(r["drift"]) > 1e-10
                or not np.array_equal(lock.suite.entropy_weights(r["path_losses"],a["slack"]),r["weights"])
                or any(r[k][j] != a[k][j] for j in (1,4) for k in ("rounds","evaluated","path_losses","gates"))):
            raise ValueError("Shared trajectories changed")
        records[*key,"uniform"] = r
    for (t,s,o,m),r in prior().items():
        if m == "adaptive" and r["schedule"]=="half":
            records[t,s,o,"uniform"] = dict(r,model="uniform",attribution=dict(r["attribution"],method="uniform"))
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    allpoints = []
    for tag,order in cfg["order"].items():
        for t in order:
            for o in (small.exp.OUTERS if tag=="small" else [0]):
                seeds = small.exp.slots(o) if o else lock.SEEDS
                for m in MODELS:
                    pair = [records[t,s,o,m] for s in seeds]
                    v = lock.base.combine(pair)
                    v.update(outer=o,panel=tag)
                    allpoints.append(v)
    splits = pd.DataFrame(allpoints)
    tasks = splits.drop(columns="outer").groupby(["panel","task","model"],as_index=False).mean(numeric_only=True)
    tasks["rank"] = tasks.groupby(["panel","task"]).logloss.rank()
    means, effects = [], []
    for name in ("field","small","all"):
        view = tasks if name == "all" else tasks[tasks.panel == name]
        means.append(view.groupby("model",as_index=False).mean(numeric_only=True).assign(panel=name))
        effects.extend(lock.base.effects(view,name,[("uniform",m) for m in lock.MODELS]))
    return dict(tasks=tasks,splits=splits,means=pd.concat(means,ignore_index=True),effects=pd.DataFrame(effects))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
