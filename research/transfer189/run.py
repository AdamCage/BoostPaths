"""189. Does independently scoring paths improve actual tabular boosting?"""
from functools import lru_cache
import json
from pathlib import Path
import time

from research.geometry187 import run as geom
from boostpaths.ratio_boost import RatioBoost
import numpy as np
import pandas as pd

uniform, source, lock = geom.uniform,geom.source,geom.lock
OUT = Path("results/189")
MODELS = ("gaussian","reuse","held","swap","restricted")
CONTROLS = ("uniform",*lock.LIBS)
PAIRS = (("held","reuse"), ("held","gaussian"), ("held","uniform"), ("swap","held"),
         ("restricted","held"),("gaussian","uniform"),*(("held",m) for m in lock.LIBS))
OUTER = uniform.small.exp.OUTERS[0]


def signature():
    cfg = geom.signature()
    if cfg != json.loads((geom.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed inputs")
    files = ("research/transfer189/run.py","research/transfer189/plan.md",
             "src/boostpaths/ratio_boost.py","src/boostpaths/ratio_kernel.py","results/188/protocol.json",
             "results/187/protocol.json","results/187/manifest.json","results/185/runs.jsonl")
    return dict(order=cfg["order"],outer=OUTER,params={m:RatioBoost(strategy=m).get_params() for m in MODELS},
                files={f:source.hash_file(f) for f in files})


def jobs():
    return [j for t,s,o,m in geom.jobs() if m=="axis" and o in (0,OUTER) for j in
            [(t,s,o,arm) for arm in MODELS]]


@lru_cache(maxsize=3)
def inputs(t,s,o):
    if o:
        x,y,test,yt,g,splits = uniform.small.prepare(t,o)
        data = reduced = x,y,test,yt,*splits[s],g
        meta = uniform.small.info(uniform.small.p.prev.registration()["splits"][t][str(o)],s)
        seeds = uniform.small.exp.slots(o)
        ix = np.arange(len(y))
    else:
        data,meta = uniform.field.load(t)
        reduced,ix = lock.drop.perturb(data,t,s)
        seeds = lock.SEEDS
    return data,meta,reduced,ix,seeds


@lru_cache(maxsize=1)
def warm():
    x = np.random.default_rng(189).normal(size=(250,6))
    for mode in ("held","gaussian"):
        m = RatioBoost(n_estimators=2,strategy=mode).fit(x,np.arange(250)%2)
        m.decision_function(x[:10])
        m.explain(x[:10])


def measure(job, method):
    t,s,o,m = job
    data,meta,reduced,ix,seeds = inputs(t,s,o)
    x,y,_,_,tr,val,g = reduced
    warm()
    start = time.process_time()
    model = method.fit(x,y,validation_indices=val,groups=g)
    cpu = time.process_time()-start
    stats = dict(**lock.base.info(model),path_losses=model.validation_loss_.tolist(),
                 gates=model.pruning_stats_.tolist(),cutoff=model.threshold_,
                 drift=getattr(model,"mean_drift_",0.),shift=getattr(model,"rms_shift_",0.),
                 retained=len(x),training_hash=source.digest(ix,tr,val),slack=model.slack_,
                 structure=lock.base.structure(model))
    r = lock.base.record(data,meta,seeds,(t,s,m),model,stats,cpu)
    validate(job,r)
    return r


def validate(key,r):
    t,s,o,m = key
    ref = geom.refs()[t,s,o]
    meta = {k:ref[k] for k in ("data_hash","design_hash","groups_hash","training_hash","retained","split_hash",
                               "groups","features","n","eligible","n_valid","n_train","n_test","slack")}
    lock.tune.p.check((t,s,m),r,meta)
    if (r.get("outer",0)!=o or abs(r["drift"]) > 1e-10
            or not np.array_equal(lock.suite.entropy_weights(r["path_losses"],r["slack"]),r["weights"])):
        raise ValueError("Unpaired fit")


def fit(job):
    return measure(job,RatioBoost(random_state=job[1],strategy=job[-1]))


def original():
    data = {k:r for k,r in uniform.prior().items() if k[3] in lock.LIBS}
    data.update({(*k,"uniform"):dict(r,model="uniform") for k,r in geom.refs().items()})
    return data


def aggregate(records, order, models, pairs):
    tasks = []
    for panel,names in order.items():
        o = OUTER if panel=="small" else 0
        seeds = uniform.small.exp.slots(o) if o else lock.SEEDS
        for t in names:
            for m in models:
                group = [records[t,s,o,m] for s in seeds]
                v = lock.base.combine(group)
                v.update(panel=panel, rounds=np.mean([k for r in group for k in r["rounds"]]))
                if m not in lock.LIBS:
                    sums = np.sum([a for r in group for a in r["gates"]],axis=0)
                    v["retention"] = sums[1]/sums[0] if sums[0] else np.nan
                    v["continued"] = np.mean([r["structure"]["continued"] for r in group])
                tasks.append(v)
    df = pd.DataFrame(tasks)
    df["rank"] = df.groupby("task").logloss.rank()
    means,effects = [],[]
    for name in ("field","small","all"):
        view = df if name=="all" else df[df.panel==name]
        means.append(view.groupby("model",as_index=False).mean(numeric_only=True).assign(panel=name))
        effects.extend(lock.base.effects(view,name,pairs))
    return dict(tasks=df,means=pd.concat(means,ignore_index=True),effects=pd.DataFrame(effects))


def tables(rows):
    records = original()
    for key,r in zip(jobs(),rows,strict=True):
        validate(key,r)
        records[key] = r
    return aggregate(records,json.loads((OUT/"protocol.json").read_bytes())["order"],(*MODELS,*CONTROLS),PAIRS)


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
