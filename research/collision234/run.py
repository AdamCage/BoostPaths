"""234. Confirm one threshold parity in 128 fields and let it branch."""
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t as student

from boostpaths.collision_paths.model import CollisionPathBoost, MODES
from boostpaths.fast_routes import CompiledAligned
from research.official233 import run as prev
from research.collision234 import game

source, LIBS = prev.source, prev.LIBS
OUT = Path("results/234")
SEEDS = tuple(range(234011,234027))
CASES = ("five","pair","shift","additive","null")
MODELS = (*MODES,*LIBS)
CAP,WIDTH,N,VALID,TEST = 64,128,4096,819,2048
MEASURES = ("risk","excess","bayes","observed","error","off","zero","native_error","native_off","cpu")


def signature():
    if prev.signature()!=json.loads((prev.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed 233")
    files = ("research/collision234/run.py","research/collision234/game.py","research/collision234/plan.md",
             "results/233/protocol.json","results/233/manifest.json","research/official233/run.py",
             "research/joint115/run.py","src/boostpaths/route_alignment.py","src/boostpaths/bit_screen.py",
             *(f"src/boostpaths/collision_paths/{k}.py" for k in ("__init__","screen","branch","model")),
             *(f"src/boostpaths/lattice_paths/{k}.py" for k in ("model","search","table","integral")))
    return dict(order=list(CASES),seeds=list(SEEDS),models=list(MODELS),cap=CAP,width=WIDTH,
                n=N,valid=VALID,test=TEST,rows=game.ROWS,refs=game.REFS,players=game.PLAYERS,
                files={p:source.hash_file(p) for p in files})


def jobs():
    return [(case,seed,m) for seed in SEEDS for case in CASES for m in MODELS]


def terms(case,cols):
    if case=="null":
        return []
    if case=="additive":
        return [(.75,[int(c)]) for c in cols[:4]]
    if case=="pair":
        return [(1.5,cols[:2]),(1.25,cols[:3])]
    if case not in ("four","five","shift"):
        raise ValueError("Unknown law")
    return [(1.5,cols[:4])] + ([(1.25,cols[:5])] if case=="five" else [])


def truth(x,case,cols):
    out = np.zeros(len(x))
    for scale,idx in terms(case,cols):
        out += scale*np.where(x[:,idx]>(.45 if case=="shift" else 0.),1.,-1.).prod(axis=1)
    return out


def exact(x,ref,case,cols):
    phi = np.zeros_like(x,dtype=float)
    for scale,idx in terms(case,cols):
        cut = .45 if case=="shift" else 0.
        a = np.where(x[:,idx]>cut,1.,-1.)
        b = np.where(ref[idx]>cut,1.,-1.)
        changed = a!=b
        delta = scale*(a.prod(axis=1)-b.prod())
        phi[:,idx] += changed*(delta/np.maximum(1,changed.sum(axis=1)))[:,None]
    return phi


def sample(case,seed):
    rng = np.random.default_rng(seed)
    cols = rng.permutation(WIDTH)[:5]
    x = rng.normal(size=(N+TEST,WIDTH))
    f = truth(x,case,cols)
    y = (rng.random(len(x))<expit(f)).astype(int)
    return (x[:N],y[:N],x[N:],y[N:],np.arange(N-VALID),np.arange(N-VALID,N),
            np.arange(WIDTH)),cols,f[N:]


@lru_cache(maxsize=1)
def warm():
    prev.search.warm()
    x = np.random.default_rng(234).normal(size=(360,14))
    y = (x[:,3]*x[:,1]*x[:,2]>0).astype(int)
    a = CollisionPathBoost(n_estimators=4,random_state=234).fit(x,y)
    fast = CompiledAligned().capture(a)
    fast.explain(x[:4],reference=x[5],groups=np.arange(x.shape[1]))


def fit(job):
    case,seed,name = job
    data,cols,f = sample(case,seed)
    x,y,z,target,tr,val,g = data
    own = name in MODES
    warm()
    start = time.process_time_ns()
    if own:
        a = CollisionPathBoost(n_estimators=CAP,random_state=seed,mode=name)
        a.fit(x,y,validation_indices=val,groups=g)
        m = CompiledAligned().capture(a)
        elapsed = time.process_time_ns()-start
        trace = a.collision_
        info = dict(rounds=a.rounds_.tolist(),weights=a.weights_.tolist(),
                    path_losses=a.validation_loss_.tolist(),stages=[])
    else:
        (m,info),_,log,clock = prev.search.search(name,seed,data,CAP,target_ns=1,replay=6)
        elapsed = clock["fixed_ns"]
        trace = None
        if log["blocks"] or info["indices"]!=list(range(6)):
            raise ValueError("Unexpected search policy")
    raw = m.decision_function(z)
    p = expit(f)
    risk = np.mean(np.logaddexp(0.,raw)-p*raw)
    bayes = np.mean(np.logaddexp(0.,f)-p*f)
    observed = np.mean(np.logaddexp(0.,raw)-target*raw)
    result = game.evaluate(m,x,z,cols,lambda v:truth(v,case,cols),
                           lambda v,r:exact(v,r,case,cols),own)
    return json.loads(source.encode(dict(case=case,seed=seed,model=name,risk=float(risk),bayes=float(bayes),
                      excess=float(risk-bayes),observed=float(observed),cpu=elapsed/1e9,cols=cols.tolist(),
                      trace=trace,**info,data=source.digest(*data,f),pred=source.digest(raw),**result)))


def tables(rows):
    by_key,choices = {},[]
    for key,r in zip(jobs(),rows,strict=True):
        c,s,m = key
        if (key!=(r["case"],r["seed"],r["model"]) or len(r["rounds"])!=6 or
                max(r["rounds"])>CAP or r["excess"]< -1.e-10 or
                (m=="catboost" and r["stages"]!=["search"]*6+["refit"]*6)):
            raise ValueError(key)
        by_key[key] = r
        if m not in MODES:
            continue
        if r["native_gap"]>1.e-8:
            raise ValueError("Native game mismatch")
        passed = False
        for phase,t in r["trace"].items():
            u = t["screen"]
            if m in ("fold","raw") and u!=by_key[c,s,"inject"]["trace"][phase]["screen"]:
                raise ValueError("Unequal proposals")
            on = bool(u and u["passed"])
            passed |= on
            wanted = r["cols"][:2 if c=="pair" else 4] if c in ("five","pair","shift") else []
            choices.append(dict(case=c,seed=s,model=m,phase=phase,rounds=t["n"],weight=r["weights"][3],
                                passed=int(on),order=len(u["fields"]) if u else 0,
                                hit=int(on and sorted(u["fields"])==sorted(wanted)),
                                selected=t["selected"],root=t["wins"][0],after=t["after"],covered=t["covered"]))
        if not passed and any(r[k]!=by_key[c,s,"pure"][k] for k in ("pred","phi","weights","rounds")):
            raise ValueError("Changed control path")
    df = pd.DataFrame(rows)
    if (df.groupby(["case","seed"])[["game","data","zero","bayes"]].nunique()!=1).any().any():
        raise ValueError("Unpaired design")
    means = df.groupby(["case","model"],as_index=False)[list(MEASURES)].mean()
    effects = []
    for case in CASES:
        for metric in ("risk","error"):
            v = df[df.case==case].pivot(index="seed",columns="model",values=metric)
            for name in MODELS:
                if name=="fold":
                    continue
                d = v.fold-v[name]
                pm = student.ppf(1.-.025/14,len(d)-1)*d.std()/np.sqrt(len(d))
                effects.append(dict(case=case,metric=metric,rival=name,delta=d.mean(),low=d.mean()-pm,
                                    high=d.mean()+pm,wins=int((d< -1.e-12).sum()),losses=int((d>1.e-12).sum())))
    return dict(means=means,effects=pd.DataFrame(effects),choices=pd.DataFrame(choices))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
