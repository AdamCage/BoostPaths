"""193. Lock one candidate and all comparisons before opening the wide panel."""
from functools import lru_cache
import json
from pathlib import Path
import time

from research.hedge192 import run as selection
from boostpaths.route_profiles import estimator
from boostpaths.mixed_subtree import MixedSubtreeBoost
import numpy as np
import pandas as pd

old = selection.pilot.lock
source,suite,base = old.source,old.suite,old.base
OUT = Path("results/193")
SEEDS = (194011,194014)
PANELS = ("america","globaldata","science")
MODELS = ("evidence","uniform",*old.LIBS)


def signature():
    cfg = selection.signature()
    if cfg != json.loads((selection.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed profiles")
    scores = selection.select(pd.read_csv(selection.OUT/"tasks.csv"))
    record = pd.read_csv(selection.OUT/"selection.csv")
    chosen = scores.query("selected").model.tolist()
    if (len(chosen)!=1 or chosen != record.query("selected").model.tolist() or
            not np.allclose(scores.value,record.value,atol=1.e-10,rtol=0.)):
        raise ValueError("Changed profile selection")
    fixed = old.verify()
    files = ("research/lock193/run.py","research/lock193/plan.md","research/wide194/plan.md",
             "research/wide194/run.py","results/181/protocol.json","results/192/protocol.json",
             "results/192/selection.csv","results/192/tasks.csv","results/192/runs.jsonl",
             "research/search083/run.py","research/sparse072/controls.py","research/validation078/bench.py",
             "src/boostpaths/route_evidence.py","src/boostpaths/route_profiles.py","src/boostpaths/ratio_boost.py",
             "src/boostpaths/ratio_kernel.py","src/boostpaths/ranked_routes.py","src/boostpaths/bit_screen.py")
    return dict(models=list(MODELS),primary=MODELS[0],profile=chosen[0],rules=cfg["profiles"][chosen[0]],
                controls=fixed["models"][2:],seeds=list(SEEDS),panels=list(PANELS),cap=fixed["cap"],
                patience=fixed["patience"],catboost_leaf_steps=fixed["catboost_leaf_steps"],
                params=MixedSubtreeBoost(schedule="half").get_params(),env=fixed["env"],
                files={p:source.hash_file(p) for p in files})


def verify():
    cfg = signature()
    if cfg != json.loads((OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed selection")
    return cfg


def method(name,seed,n=768):
    if name=="evidence":
        profile = json.loads((OUT/"protocol.json").read_bytes())["profile"]
        return estimator(profile,random_state=seed,n_estimators=n)
    if name=="uniform":
        return MixedSubtreeBoost(random_state=seed,n_estimators=n,schedule="half")
    raise ValueError(name)


@lru_cache(maxsize=5)
def warm(name):
    if name in old.LIBS:
        old.warm(name)
    else:
        x = np.random.default_rng(193).normal(size=(250,8))
        m = method(name,193,2).fit(x,np.arange(len(x))%2)
        m.decision_function(x[:5])
        m.explain(x[:5])


def measure(job,data,meta):
    t,seed,name = job
    reduced,ix = old.drop.perturb(data,t,seed)
    x,y,_,_,tr,val,g = reduced
    slack,cutoff = old.tuning(len(x),len(val),suite.controls.SLACK,1.5,.65)
    warm(name)
    start = time.process_time()
    if name in old.LIBS:
        model,stats = old.library(name,seed,reduced,slack)
    else:
        model = method(name,seed).fit(x,y,validation_indices=val,groups=g)
        stats = dict(**base.info(model),path_losses=model.validation_loss_.tolist(),
                     gates=model.pruning_stats_.tolist(),cutoff=model.threshold_,
                     drift=model.mean_drift_,shift=model.rms_shift_)
    cpu = time.process_time()-start
    stats.update(retained=len(x),training_hash=source.digest(ix,tr,val),slack=slack)
    if name not in old.LIBS:
        stats["structure"] = base.structure(model)
    return base.record(data,meta,SEEDS,job,model,stats,cpu)


def check(key,r,meta):
    t,seed,m = key
    old.check(key,r,meta)
    if m not in old.LIBS:
        old.tune.p.check(key,r,meta)
        cutoff = old.tuning(r["retained"],r["n_valid"],suite.controls.SLACK,1.5,.65)[1]
        if (r["cutoff"]!=cutoff or abs(r["drift"])>1e-10
                or any(not 0<=v["continued"]<=v["joint"]<=n for n,v in
                       zip(r["rounds"],r["structure"]["paths"],strict=True))):
            raise ValueError("Invalid tree")


def tables(records,cfg):
    points = []
    for t in cfg["order"]:
        for m in MODELS:
            pair = [records[t,s,m] for s in SEEDS]
            v = base.combine(pair)
            for k in ("retained","predict"):
                v[k] = np.mean([r[k] for r in pair])
            v["explain"] = np.mean([r["explain"]["seconds"] for r in pair])
            v["rounds"] = np.mean([n for r in pair for n in r["rounds"]])
            if m not in old.LIBS:
                for k in ("joint","continued","uses_two"):
                    v[k] = np.mean([r["structure"][k] for r in pair])
            points.append(v)
    df = pd.DataFrame(points)
    df["rank"] = df.groupby("task").logloss.rank()
    means,effects,sensitivity = [],[],[]
    for name,panel in cfg["panels"].items():
        view = df[df.task.isin(panel)]
        means.append(view.groupby("model",as_index=False).mean(numeric_only=True).assign(panel=name))
        effects.extend(base.effects(view,name,[(MODELS[0],m) for m in MODELS[1:]]))
        wide = view.pivot(index="task",columns="model",values="logloss")
        for m in MODELS[1:]:
            d = wide[MODELS[0]]-wide[m]
            loo = (d.sum()-d)/(len(d)-1)
            sensitivity.append(dict(panel=name,rival=m,median=d.median(),min_loo=loo.min(),max_loo=loo.max(),
                                    most_favorable_to_us=loo.idxmax(),most_unfavorable_to_us=loo.idxmin()))
    return dict(tasks=df,means=pd.concat(means,ignore_index=True),effects=pd.DataFrame(effects),
                sensitivity=pd.DataFrame(sensitivity))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    if not (OUT/"protocol.json").exists():
        blob = source.encode(signature())
        with (OUT/"protocol.json").open("xb") as file:
            file.write(blob)
    print("Selected",verify()["profile"])
