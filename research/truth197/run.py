"""197. Recover known reference-based logit contributions in fresh synthetic samples."""
from pathlib import Path
import time
from unittest.mock import patch

from research.lock193 import run as lock
from boostpaths.route_profiles import SHARED,estimator
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t as student

source = lock.source
OUT = Path("results/197")
SEEDS = tuple(range(197011,197027))
CASES = ("five","four","shift","additive","null")
MODELS = ("shared","random",*lock.old.LIBS)
CAP,WIDTH,N,VALID,TEST = 128,24,5120,1024,4096
ROWS,REFS,PAIRS = 32,4,8


def signature():
    lock.verify()
    files = ("research/truth197/run.py","research/truth197/plan.md","results/193/protocol.json")
    return dict(order=list(CASES),seeds=list(SEEDS),models=list(MODELS),cap=CAP,width=WIDTH,
                n=N,valid=VALID,test=TEST,rows=ROWS,refs=REFS,pairs=PAIRS,
                files={p:source.hash_file(p) for p in files})


def jobs():
    return [(case,seed,m) for seed in SEEDS for case in CASES for m in MODELS]


def terms(case,cols):
    if case=="null":
        return []
    if case=="additive":
        return [(.75,[int(c)]) for c in cols[:4]]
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


def design(sample,refs,seed):
    rng = np.random.default_rng([seed,197])
    width = sample.shape[1]
    direct = np.stack([rng.permutation(width) for _ in range(len(refs)*PAIRS)]).reshape(len(refs),PAIRS,width)
    order = np.concatenate((direct,direct[:,:,::-1]),axis=1)
    rank = np.argsort(order,axis=-1)
    mask = rank[:,:,None,:]<np.arange(width+1)[:,None]
    grid = np.where(mask[:,:,None],sample[None,None,:,None,:],refs[:,None,None,None,:])
    return np.ascontiguousarray(grid.reshape(-1,width)),rank


def permutation(predict,grid,rank,values,base):
    r,p,d = rank.shape
    scores = predict(grid).reshape(r,p,len(values),d+1)
    np.testing.assert_allclose(scores[:,:,:,0],np.broadcast_to(base[:,None,None],scores.shape[:-1]),atol=1.e-8,rtol=0.)
    np.testing.assert_allclose(scores[:,:,:,-1],np.broadcast_to(values,scores.shape[:-1]),atol=1.e-8,rtol=0.)
    part = np.take_along_axis(np.diff(scores,axis=-1),rank[:,:,None,:],axis=-1)
    phi = part.mean(axis=(0,1))
    np.testing.assert_allclose(phi.sum(axis=1)+base.mean(),values,atol=1.e-8,rtol=0.)
    return phi


def errors(m,case,cols,seed,x,z,raw,oracle,own):
    sample,refs = z[:ROWS],x[:REFS]
    grid,rank = design(sample,refs,seed)
    goal = np.mean([exact(sample,r,case,cols) for r in refs],axis=0)
    law = lambda v:truth(v,case,cols)
    np.testing.assert_allclose(goal.sum(axis=1)+law(refs).mean(),oracle[:ROWS],atol=1.e-12,rtol=0.)
    pilot = permutation(law,grid,rank,oracle[:ROWS],law(refs))
    baseline = m.decision_function(refs)
    phi = permutation(m.decision_function,grid,rank,raw[:ROWS],baseline)
    active = {i for _,idx in terms(case,cols) for i in idx}
    inactive = sorted(set(range(WIDTH))-active)

    def norm(a):
        return float(np.abs(a).sum(axis=1).mean())

    result = dict(error=norm(phi-goal),off=norm(phi[:,inactive]),noise=norm(pilot-goal),
                  zero=norm(goal),game=source.digest(sample,refs,rank,goal),phi=source.digest(phi))
    if own:
        full = np.mean([m.explain(sample,reference=r)[1] for r in refs],axis=0)
        np.testing.assert_allclose(full.sum(axis=1)+baseline.mean(),raw[:ROWS],atol=1.e-8,rtol=0.)
        result.update(exact=norm(full-goal),exact_off=norm(full[:,inactive]),approximation=norm(phi-full))
    return result


def fit(job):
    case,seed,name = job
    data,cols,f = sample(case,seed)
    x,y,z,target,tr,val,g = data
    own = name not in lock.old.LIBS
    lock.warm("evidence" if own else name)
    start = time.process_time()
    if own:
        m = estimator("shared",random_state=seed,n_estimators=CAP)
        if name=="random":
            m.rules = tuple(r._replace(fraction=0.) for r in SHARED)
        m.fit(x,y,validation_indices=val,groups=g)
        rounds = m.rounds_.tolist()
        weights = m.weights_.tolist()
        stages = []
    else:
        with patch.object(lock.old,"CAP",CAP):
            m,info = lock.old.library(name,seed,data,max(.0005,1.5/len(val)))
        rounds,weights,stages = info["rounds"],info["weights"],info["stages"]
    cpu = time.process_time()-start
    raw = m.decision_function(z)
    p = expit(f)
    risk = np.mean(np.logaddexp(0.,raw)-p*raw)
    bayes = np.mean(np.logaddexp(0.,f)-p*f)
    observed = np.mean(np.logaddexp(0.,raw)-target*raw)
    return dict(case=case,seed=seed,model=name,risk=float(risk),bayes=float(bayes),
                excess=float(risk-bayes),observed=float(observed),cpu=cpu,rounds=rounds,
                weights=weights,stages=stages,data=source.digest(*data,f),pred=source.digest(raw),
                **errors(m,case,cols,seed,x,z,raw,f,own))


def tables(rows):
    for (c,s,m),r in zip(jobs(),rows,strict=True):
        if ((c,s,m)!=(r["case"],r["seed"],r["model"]) or len(r["rounds"])!=6 or
                max(r["rounds"])>CAP or r["excess"]< -1.e-10 or
                (m=="catboost" and r["stages"]!=["search"]*6+["refit"]*6)):
            raise ValueError((c,s,m))
    df = pd.DataFrame(rows)
    if (df.groupby(["case","seed"])[["game","data","noise","zero","bayes"]].nunique()!=1).any().any():
        raise ValueError("Unpaired design")
    means = df.drop(columns="seed").groupby(["case","model"],as_index=False).mean(numeric_only=True)
    effects = []
    for case in CASES:
        for metric in ("risk","error"):
            v = df[df.case==case].pivot(index="seed",columns="model",values=metric)
            for name in MODELS[1:]:
                d = v.shared-v[name]
                pm = student.ppf(1.-.025/8,len(d)-1)*d.std()/np.sqrt(len(d))
                effects.append(dict(case=case,metric=metric,rival=name,delta=d.mean(),low=d.mean()-pm,
                                    high=d.mean()+pm,wins=int((d< -1.e-12).sum()),losses=int((d>1.e-12).sum())))
    return dict(means=means,effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
