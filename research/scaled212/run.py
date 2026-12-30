"""212. Crossed ablations of local scales and convex logit weighting."""
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from boostpaths.compact_six import CompactBoostSix
from boostpaths.scale_paths import ScalePathBoost,Recipe
from boostpaths.scale_paths.ensemble import Fitter
from boostpaths.fast_routes import CompiledAligned
from research.pilot211 import run as pilot

OUT = Path("results/212")
source,old,prior = pilot.source,pilot.old,pilot.source205
lock = old.lock
BASE = tuple(Recipe(i) for i in range(6))
SCALED = tuple(Recipe(i,scale=i in (1,5)) for i in range(6))
EXTRA = (*SCALED[:4],Recipe(1,scale=True,draws=1.),SCALED[5])
PROFILES = dict(aligned=(BASE,None),weights=(BASE,4.),scaled=(SCALED,None),joint=(SCALED,4.),
                extra=(EXTRA,None),combined=(EXTRA,4.))
LIBS = tuple(lock.old.LIBS)
PAIRS = (("scaled","aligned"),("joint","weights"),("extra","scaled"),("combined","joint"),
         ("weights","aligned"),("joint","scaled"),("combined","extra"),
         ("joint","aligned"),("extra","aligned"),("combined","aligned"),
         *((m,k) for m in PROFILES if m!="aligned" for k in LIBS))


def signature():
    if pilot.signature()!=json.loads((pilot.OUT/"protocol.json").read_bytes()):
        raise ValueError("211 signature changed")
    files = ("research/scaled212/plan.md","research/scaled212/run.py","results/200/tasks.csv",
             "results/211/protocol.json","results/211/means.csv","results/200/runs.jsonl",
             *(f"src/boostpaths/scale_paths/{m}.py" for m in ("__init__","kernel","ensemble","trajectory","weights")))
    return dict(order=json.loads((old.OUT/"protocol.json").read_bytes())["order"],
                models=list(PROFILES),libraries=list(LIBS),
                paths={k:dict(strength=s,recipes=[asdict(i) for i in a]) for k,(a,s) in PROFILES.items()},
                pairs=[list(p) for p in PAIRS],files={p:source.hash_file(p) for p in files})


def jobs():
    return [k[:3] for k in old.jobs()]


@lru_cache(maxsize=1)
def warm():
    rng = np.random.default_rng(12)
    x,y = rng.normal(size=(350,7)),np.arange(350)%2
    m = ScalePathBoost(n_estimators=2,strength=4.).fit(x,y)
    CompiledAligned().capture(m).explain(x[:2],reference=x[0])


def score(data,meta,seeds,job,model,retained,training_hash,cpu,z,yv):
    details = dict(**lock.base.info(model),path_losses=model.validation_loss_.tolist(),
                   gates=model.pruning_stats_.tolist(),cutoff=model.threshold_,
                   drift=model.mean_drift_,shift=model.rms_shift_,retained=retained,
                   training_hash=training_hash,slack=model.slack_,aligned=model.aligned_counts_.tolist(),
                   initial=model.initial_weights_.tolist(),margins=source.digest(z))
    for k,w in (("joint_prior",model.initial_weights_),("joint_loss",model.weights_)):
        f = z@w
        details[k] = float(np.mean(np.logaddexp(0.,f)-yv*f))
    snapshot = CompiledAligned().capture(model)
    r = lock.base.record(data,meta,seeds,job,snapshot,details,cpu)
    lock.old.old.check_record(r,job,meta,768)
    return r


def fit(job):
    t,s,o = job
    data,meta,reduced,ix,seeds = prior.inputs(t,s,o)
    x,y,_,_,tr,val,g = reduced
    train,va = CompactBoostSix()._split(y,val)
    training_hash = source.digest(ix,tr,val)
    warm()
    begin = time.process_time()
    bank = Fitter(x,y,train,va,s,768)
    preparation = time.process_time()-begin
    cache,records,clocks = {},{},{}
    for name,(recipes,strength) in PROFILES.items():
        paths = []
        cost = preparation
        for i,spec in enumerate(recipes):
            if (i,spec) not in cache:
                start = time.process_time()
                path = bank.path(spec,i)
                cache[i,spec] = path,time.process_time()-start
            path,runtime = cache[i,spec]
            paths.append(path)
            cost += runtime
        begin = time.process_time()
        model = ScalePathBoost(random_state=s,recipes=recipes,strength=strength)
        bank.assemble(model,paths,g,np.array([0,1]),recipes,copy=True)
        cost += time.process_time()-begin
        z = np.column_stack([p.margin for p in paths])
        r = score(data,meta,seeds,(t,s,name),model,len(x),training_hash,cost,z,y[va])
        clocks[name] = {k:r.pop(k) for k in ("cpu","predict","explain")}
        records[name] = r
    return dict(task=t,seed=s,records=records,cpu=clocks)


def tables(rows):
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    original = {(r["task"],r["seed"]):r for seq in pilot.registered()[0].values() for r in seq}
    pairs = {}
    for (t,s,o),v in zip(jobs(),rows,strict=True):
        r = v["records"]["aligned"]
        a = original[t,s]
        for k in ("data_hash","split_hash","design_hash","training_hash","slack","gates",
                  "rounds","pred_hash","curves_hash","evaluated","path_losses","weights"):
            if r[k]!=a[k]:
                raise ValueError(("200 baseline",t,s,k))
        for m in PROFILES:
            r = v["records"][m]
            if (r["task"],r["seed"],r["model"])!=(t,s,m) or abs(r["drift"])>1.e-10:
                raise ValueError(("212 pairing",t,s,m))
            pairs.setdefault((t,m),[]).append(dict(**r,**v["cpu"][m]))
    frame = pd.read_csv(old.OUT/"tasks.csv")
    points = frame[frame.model.isin(LIBS)][list(old.FIELDS)].to_dict("records")
    for pair in pairs.values():
        v = lock.base.combine(pair)
        points.append({k:v[k] for k in old.FIELDS})
    panel = {t:name for name,tasks in cfg["order"].items() for t in tasks}
    df = pd.DataFrame(points)
    df["panel"] = df.task.map(panel)
    df["limit"] = df.task.map(pilot.registered()[1])
    df["rank"] = df.groupby("task").logloss.rank()
    means,effects = [],[]
    for name in (*cfg["order"],"all","cap","rest"):
        view = df if name=="all" else df[(df.panel==name)|(df.limit==name)]
        means.append(view.groupby("model",as_index=False).mean(numeric_only=True).assign(panel=name))
        effects.extend(lock.base.effects(view,name,PAIRS))
    return dict(tasks=df,means=pd.concat(means,ignore_index=True),effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
