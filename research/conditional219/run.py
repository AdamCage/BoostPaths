"""219. A four-way regime controlling which variable matters next."""
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit,ndtri

from boostpaths.fork_table import ARITY, dictionary
from boostpaths.scale_paths import trajectory
from research.transfer218 import run as transfer
from research.branch207 import run as old

OUT = Path("results/219")
ref,source = old.ref,old.source
CASES = ("visible","silent","axis")
SEEDS = tuple(range(219012,219028))
LIBS = tuple(ref.lock.old.LIBS)
MODELS = ("scaled","axis_only",*LIBS,"aligned","projected","hybrid")


def signature():
    if transfer.signature()!=json.loads((transfer.OUT/"protocol.json").read_bytes()):
        raise ValueError("218 changed")
    files = ("research/conditional219/plan.md","research/conditional219/run.py","results/218/protocol.json",
             "results/207/protocol.json","research/branch207/run.py","research/truth197/run.py",
             "src/boostpaths/grown_routes/model.py","src/boostpaths/grown_routes/search.py")
    return dict(order=list(CASES),seeds=list(SEEDS),models=list(MODELS),primary="visible",
                comparisons=list(MODELS[1:5]),metrics=["risk","error"],cap=ref.CAP,width=ref.WIDTH,
                n=ref.N,test=ref.TEST,valid=ref.VALID,files={f:source.hash_file(f) for f in files})


def jobs():
    return [(t,s,m) for s in SEEDS for t in CASES for m in MODELS]


def terms(case,cols):
    u = list(map(int,cols[:1 if case=="axis" else 4]))
    v,w = map(int,cols[4:6])
    main = [] if case=="silent" else [(1.5,u)]
    return main+[(.7,[v]),(.7,[w]),(.7,[*u,v]),(-.7,[*u,w])]


def sample(case,seed):
    rng = np.random.default_rng([219,seed,CASES.index(case)])
    cols = rng.permutation(ref.WIDTH)[:6]
    x = rng.normal(size=(ref.N+ref.TEST,ref.WIDTH))
    x[:,cols[:4]] -= ndtri(rng.uniform(.25,.75,4))
    a = x[:,cols]
    signs = np.where(a>0.,1.,-1.)
    u = signs[:,0] if case=="axis" else signs[:,:4].prod(axis=1)
    f = (0. if case=="silent" else 1.5)*u+1.4*np.where(u>0.,signs[:,4],signs[:,5])
    y = (rng.random(len(x))<expit(f)).astype(int)
    return (x[:ref.N],y[:ref.N],x[ref.N:],y[ref.N:],np.arange(ref.N-ref.VALID),
            np.arange(ref.N-ref.VALID,ref.N),np.arange(ref.WIDTH)),cols,f[ref.N:]


def continuation(tree,cols):
    found,below,linked = False,False,False
    marked = set()
    width,offset = 1,0
    for radix in tree.fanout:
        new = set()
        for parent in range(width):
            node = tree.nodes[offset+parent]
            fields = set(node[1:1+ARITY[node[0]]])
            local = node[0]==4 and fields==set(cols[:4])
            if local:
                found = True
            if parent in marked:
                below |= bool(fields)
                linked |= bool(fields.intersection(cols[4:6]))
            if local or parent in marked:
                new.update(range(parent*radix,(parent+1)*radix))
        marked = new
        offset += width
        width *= radix
    return int(found),int(below),int(linked)


def model(name,seed,n):
    if name=="hybrid":
        return old.GrowingRouteBoost(random_state=seed,n_estimators=n,alignment="hybrid")
    return transfer.estimator("scaled" if name=="axis_only" else name,seed,n)


@lru_cache(maxsize=8)
def warm(m):
    if m not in LIBS:
        model(m,219,2).fit(np.random.default_rng(42).normal(size=(500,8)),np.arange(500)%2)


def axis_dictionary(active,sizes,seed,geometry):
    return dictionary(active,sizes,seed,"axis")


def fit(job):
    t,s,m = job
    warm(m)
    with ExitStack() as context:
        context.enter_context(patch.object(ref,"terms",terms))
        context.enter_context(patch.object(ref,"sample",sample))
        if m in LIBS:
            return ref.fit(job)
        if m=="axis_only":
            rules = tuple(r._replace(fraction=0.) for r in trajectory.SHARED)
            context.enter_context(patch.object(trajectory,"SHARED",rules))
            context.enter_context(patch.object(trajectory,"dictionary",axis_dictionary))
        a = model(m,s,ref.CAP)
        context.enter_context(patch.object(ref,"estimator",lambda *args,**kwargs:a))
        row = ref.fit((t,s,"shared"))
        cols = np.random.default_rng([219,s,CASES.index(t)]).permutation(ref.WIDTH)[:6]
        trees = [tree for _,_,_,seq in a.estimators_ for tree in seq]
        joint = sum(bool(np.any(z.nodes[:,0]>1)) for z in trees)
        if m=="axis_only" and joint:
            raise ValueError("Composites in axis control")
        found,below,linked = np.sum([continuation(tree,cols) for tree in trees],axis=0).tolist()
        return dict(row,model=m,joint=joint,found=found,below=below,linked=linked)


def tables(rows):
    for k,r in zip(jobs(),rows,strict=True):
        if k!=(r["case"],r["seed"],r["model"]) or max(r["rounds"])>ref.CAP:
            raise ValueError(k)
        if r["model"]=="catboost" and r["stages"]!=["search"]*6+["refit"]*6:
            raise ValueError("CatBoost configuration")
        if r["model"] not in LIBS and not 0<=r["linked"]<=r["below"]<=r["found"]<=r["joint"]<=sum(r["rounds"]):
            raise ValueError("Inconsistent branch counts")
    df = pd.DataFrame(rows)
    if (df.groupby(["case","seed"])[["game","data","noise","zero","bayes"]].nunique()!=1).any().any():
        raise ValueError("Unpaired design")
    means = df.drop(columns="seed").groupby(["case","model"],as_index=False).mean(numeric_only=True)
    effects = []
    for case in CASES:
        for metric in ("risk","error"):
            v = df[df.case==case].pivot(index="seed",columns="model",values=metric)
            for name in MODELS[1:]:
                d = v.scaled-v[name]
                pm = ref.student.ppf(1.-.025/8,len(d)-1)*d.std()/np.sqrt(len(d))
                effects.append(dict(case=case,metric=metric,rival=name,delta=d.mean(),low=d.mean()-pm,
                                    high=d.mean()+pm,wins=int((d< -1.e-12).sum()),losses=int((d>1.e-12).sum())))
    return dict(means=means,effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
