"""229. Residual expert screening on matched synthetic draws and two existing panels."""
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t as student

from boostpaths.fast_routes import CompiledAligned
from boostpaths.peel_paths.model import ResidualRouteBoost, propose
from boostpaths.scale_paths.trajectory import prepare
from research.mixed228 import run as old

OUT = Path("results/229")
source,ref,prev = old.source,old.ref,old.prev
prior,transfer = prev.prior,prev.transfer
NEW = ("residual","exclude")
CASES = ("dominant","mixed","twins")
SEEDS = tuple(range(229011,229035))
MODELS = (*NEW,"original","scaled",*old.LIBS)
FIELDS = ("risk","observed","error","bayes","noise","exact","off","experts","found",
          "selector","weight","peeled","next","pair","switch","contrast","cpu")


def signature():
    if old.signature()!=json.loads((old.OUT/"protocol.json").read_bytes()):
        raise ValueError("228 sources changed")
    files = ("research/peel229/run.py","research/peel229/plan.md","results/228/manifest.json",
             "results/228/protocol.json","results/227/runs.jsonl","results/227/tasks.csv",
             "src/boostpaths/peel_paths/__init__.py","src/boostpaths/peel_paths/model.py")
    return dict(order=list(CASES),seeds=list(SEEDS),models=list(MODELS),primary=CASES[0],
                comparisons=list(MODELS[2:]),metrics=["risk","error"],cap=ref.CAP,width=ref.WIDTH,
                n=ref.N,test=ref.TEST,valid=ref.VALID,real=prev.ref.order(),step=10,
                files={p:source.hash_file(p) for p in files})


def jobs():
    return [("real",t,s,o) for t,s,o in prev.jobs()]+[
           ("synthetic",t,s,m) for s in SEEDS for t in CASES for m in MODELS]


def terms(case,cols):
    result = old.terms("dominant" if case=="twins" else case,cols)
    return [(1.65 if case=="twins" and indices==[int(cols[7])] else v,indices)
            for v,indices in result]


def sample(case,seed):
    if case!="twins":
        return old.sample(case,seed)
    data,cols,_ = old.sample("dominant",seed)
    x,_,z,_,tr,val,groups = data
    rng = np.random.default_rng([228,seed])
    rng.permutation(ref.WIDTH)
    rng.normal(size=(ref.N+ref.TEST,ref.WIDTH))
    rng.uniform(.25,.75,4)
    signs = np.where(np.vstack([x,z])[:,cols]>0.,1.,-1.)
    u = signs[:,:4].prod(axis=1)
    f = (1.4*np.where(u>0.,signs[:,4],signs[:,5])+1.65*signs[:,6:8].sum(axis=1)
         +.35*signs[:,8:].sum(axis=1))
    y = (rng.random(len(f))<expit(f)).astype(int)
    return (x,y[:ref.N],z,y[ref.N:],tr,val,groups),cols,f[ref.N:]


def estimator(name,s,n):
    if name in NEW:
        return ResidualRouteBoost(n_estimators=n,random_state=s,screen=name)
    return old.estimator("all" if name=="original" else name,s,n)


@lru_cache(maxsize=4)
def warm(m):
    estimator(m,42,1).fit(np.random.default_rng(42).normal(size=(512,8)),np.arange(512)%2)


def synthetic(t,s,m):
    with patch.object(ref,"terms",terms),patch.object(ref,"sample",sample):
        if m in old.LIBS:
            return ref.fit((t,s,m))
        warm(m)
        model = estimator(m,s,ref.CAP)
        with patch.object(ref,"estimator",lambda *a,**kw:model):
            row = ref.fit((t,s,"shared"))
    if m=="scaled":
        return dict(row,model=m)
    cols = np.random.default_rng([228,s]).permutation(ref.WIDTH)[:14]
    rule = model.competition_["rule"]
    seq = model.competition_["sequence"]
    pair = rule is not None and {rule["left"]["column"],rule["right"]["column"]}==set(cols[4:6])
    selector = rule is not None and set(rule["columns"])==set(cols[:4])
    screen = getattr(model,"screening_",None)
    return dict(row,model=m,experts=int(pair),found=int(pair and selector),selector=int(selector),
                fields=cols.tolist(),weight=float(model.weights_[1]),info=model.competition_,screen=screen,
                peeled=int(screen["removed"] is not None) if screen is not None else None,
                **{k:seq.count(k) for k in ("next","pair","switch","contrast")})


@lru_cache(maxsize=1)
def original():
    return {(r["task"],r["seed"]):r for r in map(json.loads,(prev.OUT/"runs.jsonl").read_bytes().splitlines())}


def real(t,s,o):
    if o is None:
        data,meta = transfer.panel.load(t)
        reduced,identity = transfer.bench.design(data,t,s)
        seeds = transfer.panel.seal.SEEDS
    else:
        data,meta,reduced,ix,seeds = prior.prior.inputs(t,s,o)
        identity = dict(training_hash=source.digest(ix,*reduced[4:6]),retained=len(ix))
    initial = original()[t,s]
    base = initial["records"]["all"]
    for k in ("data_hash","split_hash","design_hash","groups_hash","training_hash","retained"):
        if base[k]!={**meta,**identity}[k]:
            raise ValueError((t,s,"input",k))
    x,y,_,_,tr,val,groups = reduced
    ti,vi = prev.CompactBoostSix(random_state=s)._split(y,val)
    encoded = prepare(x[ti],96)
    panel = "transfer" if o is None else "develop"
    control = prev.ref.order()[panel].index(t)%10==0
    records,traces,screens,proposals = {},{},{},{}
    for mode in NEW:
        rule,info = propose(encoded,y[ti],groups,s,mode)
        screens[mode] = info
        proposals[mode] = json.loads(source.encode(asdict(rule))) if rule is not None else None
        changed = info["removed"] is not None
        if not changed and proposals[mode]!=initial["traces"]["all"]["rule"]:
            raise ValueError((t,s,"unexpected proposal"))
        if not changed and not (control and mode=="residual"):
            continue
        model = estimator(mode,s,768).fit(x,y,validation_indices=val,groups=groups)
        if model.screening_!=info or model.competition_["rule"]!=(asdict(rule) if rule is not None else None):
            raise ValueError((t,s,"inconsistent estimator"))
        stats = dict(**identity,**prior.lock.base.info(model),path_losses=model.validation_loss_.tolist(),
                     gates=model.pruning_stats_.tolist(),cutoff=model.threshold_,slack=model.slack_,
                     drift=model.mean_drift_,shift=model.rms_shift_,aligned=model.aligned_counts_.tolist())
        snapshot = CompiledAligned().capture(model)
        rec = prior.lock.base.record(data,meta,seeds,(t,s,mode),snapshot,stats,0.)
        for k in ("cpu","predict","explain"):
            rec.pop(k)
        if not changed and any(rec[k]!=base[k] for k in ("pred_hash","rounds","weights","curves_hash","path_losses")):
            raise ValueError((t,s,"baseline mismatch"))
        records[mode],traces[mode] = rec,model.competition_
    return dict(task=t,seed=s,panel=panel,training_hash=identity["training_hash"],
                screens=screens,proposals=proposals,records=records,traces=traces)


def fit(job):
    kind,t,s,m = job
    out = real(t,s,m) if kind=="real" else synthetic(t,s,m)
    return json.loads(source.encode(out))


def real_tables(rows):
    groups,count = {},[]
    for (t,s,o),r in zip(prev.jobs(),rows,strict=True):
        if (t,s)!=(r["task"],r["seed"]):
            raise ValueError("Task order")
        base = original()[t,s]["records"]["all"]
        for m in NEW:
            rec = r["records"].get(m,base)
            pair = dict(rec,model=m,cpu=0.,predict=0.,explain=dict(seconds=0.))
            groups.setdefault((t,m),[]).append(pair)
            count.append(dict(task=t,seed=s,model=m,removed=r["screens"][m]["removed"],
                              full=int(m in r["records"]),delta=rec["logloss"]-base["logloss"]))
    controls = pd.read_csv(prev.OUT/"tasks.csv")
    controls = controls[controls.model.isin(("all",*prev.CONTROLS))].replace({"model":{"all":"original"}})
    added = pd.DataFrame([prior.lock.base.combine(pair) for pair in groups.values()])[list(prev.ref.FIELDS)]
    added["panel"] = added.task.map({t:k for k,seq in prev.ref.order().items() for t in seq})
    frame = pd.concat([controls,added],ignore_index=True)
    means,effects = [],[]
    for panel in ("develop","transfer","all"):
        block = frame if panel=="all" else frame[frame.panel==panel]
        means.append(block.groupby("model",as_index=False)[list(prev.FIELDS)].mean().assign(panel=panel))
        for metric in prev.FIELDS:
            wide = block.pivot(index="task",columns="model",values=metric)
            for name in MODELS[1:]:
                d = wide["residual"]-wide[name]
                pm = student.ppf(.975,len(d)-1)*d.std()/len(d)**.5
                effects.append(dict(panel=panel,metric=metric,rival=name,n=len(d),delta=d.mean(),
                                    low=d.mean()-pm,high=d.mean()+pm,less=int((d< -1e-12).sum()),
                                    more=int((d>1e-12).sum())))
    return dict(tasks=frame,screen=pd.DataFrame(count),real_effects=pd.DataFrame(effects),
                real_means=pd.concat(means,ignore_index=True))


def tables(rows):
    cut = len(prev.jobs())
    out = real_tables(rows[:cut])
    data = rows[cut:]
    records = {k[1:]:r for k,r in zip(jobs()[cut:],data,strict=True)}
    for (t,s,m),r in records.items():
        if (t,s,m)!=(r["case"],r["seed"],r["model"]) or max(r["rounds"])>ref.CAP:
            raise ValueError((t,s,m))
        if m=="catboost" and r["stages"]!=["search"]*6+["refit"]*6:
            raise ValueError("CatBoost configuration")
        if m in NEW and not r["peeled"]:
            if any(r[k]!=records[t,s,"original"][k] for k in ("pred","phi","rounds","weights","info")):
                raise ValueError("Changed fallback")
    df = pd.DataFrame([{k:r.get(k) for k in ("case","seed","model",*FIELDS)} for r in data])
    frame = pd.DataFrame(data)
    if (frame.groupby(["case","seed"])[["game","data","noise","zero","bayes"]].nunique()!=1).any().any():
        raise ValueError("Unpaired design")
    means = df.drop(columns="seed").groupby(["case","model"],as_index=False).mean(numeric_only=True)
    effects = []
    for case in CASES:
        for metric in ("risk","error"):
            v = df[df.case==case].pivot(index="seed",columns="model",values=metric)
            for name in MODELS[1:]:
                d = v["residual"]-v[name]
                pm = student.ppf(1.-.025/12,len(d)-1)*d.std()/np.sqrt(len(d))
                effects.append(dict(case=case,metric=metric,rival=name,delta=d.mean(),low=d.mean()-pm,
                                    high=d.mean()+pm,wins=int((d< -1.e-12).sum()),losses=int((d>1.e-12).sum())))
    return dict(out,means=means,effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
