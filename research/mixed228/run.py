"""228. Nonexclusive conditional structure with additive nuisance predictors."""
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit,ndtri

from boostpaths.step_switch import CompetingRouteBoost
from boostpaths.switch_paths import SwitchRouteBoost
from boostpaths.scale_paths import ScalePathBoost
from research.compete227 import run as prev

ref = prev.ref.synthetic.ref
source = prev.source
OUT = Path("results/228")
CASES = ("mixed","dominant")
SEEDS = tuple(range(228011,228027))
LIBS = tuple(ref.lock.old.LIBS)
MODELS = ("all","scaled","pair","direct",*LIBS,"switch")


def signature():
    if prev.signature()!=json.loads((prev.OUT/"protocol.json").read_bytes()):
        raise ValueError("227 protocol changed")
    files = ("research/mixed228/run.py","research/mixed228/plan.md","results/227/protocol.json",
             "research/truth197/run.py","research/conditional219/run.py")
    return dict(order=list(CASES),seeds=list(SEEDS),models=list(MODELS),primary=CASES[0],
                comparisons=list(MODELS[1:-1]),metrics=["risk","error"],cap=ref.CAP,width=ref.WIDTH,
                n=ref.N,test=ref.TEST,valid=ref.VALID,files={f:source.hash_file(f) for f in files})


def jobs():
    return [(t,s,m) for s in SEEDS for t in CASES for m in MODELS]


def terms(case,cols):
    original = prev.ref.synthetic.old.terms("silent",cols)
    return original+[(1.65 if i==0 and case=="dominant" else .35,[int(c)])
                    for i,c in enumerate(cols[6:])]


def sample(case,seed):
    rng = np.random.default_rng([228,seed])
    cols = rng.permutation(ref.WIDTH)[:14]
    x = rng.normal(size=(ref.N+ref.TEST,ref.WIDTH))
    x[:,cols[:4]] -= ndtri(rng.uniform(.25,.75,4))
    signs = np.where(x[:,cols]>0.,1.,-1.)
    u = signs[:,:4].prod(axis=1)
    f = 1.4*np.where(u>0.,signs[:,4],signs[:,5])+.35*signs[:,6:].sum(axis=1)
    if case=="dominant":
        f += 1.30*signs[:,6]
    y = (rng.random(len(x))<expit(f)).astype(int)
    return (x[:ref.N],y[:ref.N],x[ref.N:],y[ref.N:],np.arange(ref.N-ref.VALID),
            np.arange(ref.N-ref.VALID,ref.N),np.arange(ref.WIDTH)),cols,f[ref.N:]


def estimator(name,s,n):
    if name=="direct":
        return SwitchRouteBoost(n_estimators=n,random_state=s)
    if name=="scaled":
        return ScalePathBoost(n_estimators=n,random_state=s)
    return CompetingRouteBoost(n_estimators=n,random_state=s,mode=name)


@lru_cache(maxsize=5)
def warm(name):
    estimator(name,42,1).fit(np.random.default_rng(42).normal(size=(512,8)),np.arange(512)%2)


def fit(job):
    t,s,m = job
    with patch.object(ref,"terms",terms),patch.object(ref,"sample",sample):
        if m in LIBS:
            return ref.fit(job)
        warm(m)
        model = estimator(m,s,ref.CAP)
        with patch.object(ref,"estimator",lambda *a,**kw:model):
            row = ref.fit((t,s,"shared"))
    if m=="scaled":
        return dict(row,model=m)
    cols = np.random.default_rng([228,s]).permutation(ref.WIDTH)[:14]
    if m=="direct":
        rule = model.switch_["proposal"]
        i = model.switch_index_
        detail = dict(kept=int(i is not None),weight=float(model.weights_[i]) if i is not None else 0.,
                      info=model.switch_)
    else:
        rule = model.competition_["rule"]
        seq = model.competition_["sequence"]
        detail = dict(weight=float(model.weights_[1]),info=model.competition_,
                      **{k:seq.count(k) for k in ("next","pair","switch","contrast")})
    pair = rule is not None and {rule["left"]["column"],rule["right"]["column"]}==set(cols[4:6])
    full = pair and set(rule["columns"])==set(cols[:4])
    result = dict(row,model=m,experts=int(pair),found=int(full),fields=cols.tolist(),**detail)
    return json.loads(source.encode(result))


def tables(rows):
    records = {k:r for k,r in zip(jobs(),rows,strict=True)}
    for (t,s,m),r in records.items():
        if (t,s,m)!=(r["case"],r["seed"],r["model"]) or max(r["rounds"])>ref.CAP:
            raise ValueError((t,s,m))
        if m=="catboost" and r["stages"]!=["search"]*6+["refit"]*6:
            raise ValueError("CatBoost configuration")
        if m=="direct" and not r["kept"]:
            if any(r[k]!=records[t,s,"scaled"][k] for k in ("pred","phi","rounds","weights")):
                raise ValueError("Changed fallback")
    wanted = ("case","seed","model","risk","observed","error","bayes","noise","exact","off",
              "experts","found","weight","kept","next","pair","switch","contrast","cpu")
    df = pd.DataFrame([{k:r.get(k) for k in wanted} for r in rows])
    frame = pd.DataFrame(rows)
    if (frame.groupby(["case","seed"])[["game","data","noise","zero","bayes"]].nunique()!=1).any().any():
        raise ValueError("Unpaired design")
    means = df.drop(columns="seed").groupby(["case","model"],as_index=False).mean(numeric_only=True)
    effects = []
    for case in CASES:
        for metric in ("risk","error"):
            v = df[df.case==case].pivot(index="seed",columns="model",values=metric)
            for name in MODELS[1:]:
                d = v["all"]-v[name]
                pm = ref.student.ppf(1.-.025/12,len(d)-1)*d.std()/np.sqrt(len(d))
                effects.append(dict(case=case,metric=metric,rival=name,delta=d.mean(),low=d.mean()-pm,
                                    high=d.mean()+pm,wins=int((d< -1.e-12).sum()),losses=int((d>1.e-12).sum())))
    return dict(means=means,effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
