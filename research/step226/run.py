"""226. Force or compete with a single conditional Newton step at fixed prefixes."""
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t as student

from boostpaths.step_switch.candidates import alternatives, cells
from boostpaths.switch_paths.screen import search, confirm
from boostpaths.scale_paths.ensemble import Fitter, CompactBoostSix
from boostpaths.scale_paths.trajectory import _encode, predict
from research.reuse223 import run as ref

OUT = Path("results/226")
source,prior,transfer = ref.source,ref.prior,ref.transfer
CASES = ("silent","visible","axis")
SEEDS = tuple(range(226011,226043))
MODELS = ("none","next","pair","switch","contrast","compete")
TIMES = ("quarter","last")
PAIRS = [(k,"next") for k in MODELS if k not in ("next","none")]+[(k,"none") for k in MODELS[1:]]+[("switch","pair")]


def signature():
    if ref.signature()!=json.loads((ref.OUT/"protocol.json").read_bytes()):
        raise ValueError("223 sources changed")
    files = ("research/step226/run.py","research/step226/plan.md","results/225/manifest.json",
             "src/boostpaths/step_switch/candidates.py","results/223/runs.jsonl","results/223/protocol.json")
    return dict(order=ref.order(),cases=list(CASES),seeds=list(SEEDS),slot=1,models=list(MODELS),
                times=list(TIMES),files={p:source.hash_file(p) for p in files})


def jobs():
    return [(False,*job) for job in ref.jobs()]+[(True,t,s,None) for s in SEEDS for t in CASES]


@lru_cache(maxsize=1)
def saved():
    return {(r["task"],r["seed"]):r for r in map(json.loads,(ref.OUT/"runs.jsonl").read_bytes().splitlines())}


def inputs(synth,t,s,o):
    if synth:
        data,_,truth = ref.synthetic.old.sample(t,s)
        return data,expit(truth),""
    if o is None:
        data,meta = transfer.panel.load(t)
        reduced,identity = transfer.bench.design(data,t,s)
    else:
        data,meta,reduced,ix,seeds = prior.prior.inputs(t,s,o)
        identity = dict(training_hash=source.digest(ix,*reduced[4:6]),retained=len(ix))
    initial = ref.original()[t,s]
    for k in ("data_hash","split_hash","design_hash","groups_hash","training_hash","retained"):
        if initial[k]!={**meta,**identity}[k]:
            raise ValueError((t,s,"input",k))
    return reduced,reduced[3],identity["training_hash"]


def measure(f,y):
    return float(np.mean(np.logaddexp(0.,f)-y*f))


def route(rule,grid):
    return rule.left.apply(grid),rule.right.apply(grid),rule.regime(grid)


def fit(job):
    synth,t,s,o = job
    (x,y,z,_,tr,val,groups),target,identifier = inputs(*job)
    ti,vi = CompactBoostSix(random_state=s)._split(y,val)
    bank = Fitter(x,y,ti,vi,s,128 if synth else 768)
    path = bank.path(prior.SCALED[1],1,False)
    n = path.rounds
    grid,cuts,sizes,_ = bank.full
    test = _encode(z,cuts)
    rule = search(bank.inner,y[ti],groups,s)
    passed = False
    if rule is not None:
        passed = confirm(rule,_encode(x[vi],bank.inner[1]),y[vi])["passed"]
    out = dict(task=t,seed=s,synth=synth,n=int(n),chosen_loss=float(path.curve[n-1]),
               proposal=None if rule is None else asdict(rule),passed=passed,training_hash=identifier,
               test=source.digest(z,target),size=len(x),test_size=len(z),points={})
    if not synth:
        base,archive = ref.original()[t,s],saved()[t,s]["info"]
        if (n!=base["rounds"][1] or out["chosen_loss"]!=base["path_losses"][1]
                or passed!=archive["passed"] or json.loads(source.encode(out))["proposal"]!=archive["proposal"]):
            raise ValueError(("old path or proposal changed",t,s))
    if rule is not None:
        final = rule.transfer(bank.inner[1],cuts)
        a,b,u = route(final,grid)
        train8 = cells(a,b,u)
        test8 = cells(*route(final,test))
        out["refit"] = asdict(final)
    bias,_,_,trees = path.fit
    for stage,k in zip(TIMES,(n//4,n-1),strict=True):
        prefix = bias,cuts,sizes,trees[:k]
        f = predict(prefix,grid)
        raw = predict(prefix,test)
        nxt = trees[k]
        methods = dict(none=(f,raw),next=(f+nxt.predict(grid,sizes),raw+nxt.predict(test,sizes)))
        details = dict(iteration=int(k))
        if rule is not None:
            prob = expit(f)
            g,h = y-prob,np.maximum(prob*(1.-prob),1.e-6)
            values = alternatives(g,h,a,b,u)
            for name,v in values.items():
                methods[name] = f+v[train8],raw+v[test8]
            details["values"] = {key:v.tolist() for key,v in values.items()}
            for key,weights in (("g",g),("h",h),("count",None)):
                details[key] = np.bincount(train8,weights=weights,minlength=8).tolist()
        else:
            for name in MODELS[2:-1]:
                methods[name] = methods["next"]
        train_loss = {name:measure(v[0],y) for name,v in methods.items()}
        winner = min(MODELS[1:-1],key=train_loss.get)
        methods["compete"] = methods[winner]
        train_loss["compete"] = train_loss[winner]
        out["points"][stage] = dict(**details,train=train_loss,winner=winner,
                loss={name:measure(v[1],target) for name,v in methods.items()},
                pred={name:source.digest(v[1]) for name,v in methods.items()})
    return json.loads(source.encode(out))


def tables(rows):
    points,counts,means = [],[],[]
    for job,r in zip(jobs(),rows,strict=True):
        if (r["synth"],r["task"],r["seed"])!=job[:3]:
            raise ValueError("Order")
        for stage,p in r["points"].items():
            for case in ([r["task"]] if r["synth"] else (["real","passed"] if r["passed"] else ["real"])):
                points.append(dict(case=case,stage=stage,task=r["task"],seed=r["seed"],winner=p["winner"],**p["loss"]))
    df = pd.DataFrame(points)
    for (case,stage),frame in df.groupby(["case","stage"],sort=True):
        unit = frame.groupby("task")[list(MODELS)].mean() if case=="real" else frame[list(MODELS)]
        for name in MODELS[1:-1]:
            counts.append(dict(case=case,stage=stage,model=name,wins=int((frame.winner==name).sum())))
        for left,right in PAIRS:
            d = unit[left]-unit[right]
            h = student.ppf(.975,len(d)-1)*d.std()/len(d)**.5
            means.append(dict(case=case,stage=stage,model=left,rival=right,n=len(d),value=unit[left].mean(),
                 baseline=unit[right].mean(),delta=d.mean(),low=d.mean()-h,high=d.mean()+h,
                 wins=int((d< -1e-12).sum()),losses=int((d>1e-12).sum())))
    return dict(points=df,choices=pd.DataFrame(counts),means=pd.DataFrame(means))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
