"""207. Frozen shifted-parity experiments for adaptive support growth."""
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit,ndtri

from boostpaths.grown_routes import GrowingRouteBoost
from research.vary199 import run as old

ref,source = old.ref,old.source
OUT = Path("results/207")
CASES = ("interior","edge","partial","varying","main")
SEEDS = tuple(range(207011,207027))
MODELS = ("hybrid","refine",*ref.lock.old.LIBS,"grow")


def signature():
    if old.signature()!=json.loads((old.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed benchmark")
    files = ("research/branch207/plan.md","research/branch207/run.py","results/199/protocol.json",
             "results/201/protocol.json","research/seal201/sweep.py","results/205/sweep.csv",
             *(f"src/boostpaths/grown_routes/{m}.py" for m in ("__init__","search","model")))
    return dict(order=list(CASES),seeds=list(SEEDS),models=list(MODELS),cap=ref.CAP,
                files={p:source.hash_file(p) for p in files})


def jobs():
    return [(t,s,m) for s in SEEDS for t in CASES for m in MODELS]


def terms(case,cols):
    if case in ("main","varying"):
        return old.terms(case,cols)
    if case not in CASES:
        raise ValueError(case)
    return [(1.5,cols[:4])]


def sample(case,seed):
    if case in ("main","varying"):
        return old.sample(case,seed)
    rng = np.random.default_rng(seed)
    cols = rng.permutation(ref.WIDTH)[:8]
    q = rng.uniform(.125,.875,ref.WIDTH)
    if case=="edge":
        q[cols[:4]] = [.125,.875,.125,.875]
    if case=="partial":
        q[cols[:4]] = [.5,.5,.125,.875]
    x = rng.normal(size=(ref.N+ref.TEST,ref.WIDTH))-ndtri(q)
    f = ref.truth(x,case,cols)
    y = (rng.random(len(x))<expit(f)).astype(int)
    return (x[:ref.N],y[:ref.N],x[ref.N:],y[ref.N:],np.arange(ref.N-ref.VALID),
            np.arange(ref.N-ref.VALID,ref.N),np.arange(ref.WIDTH)),cols,f[ref.N:]


@lru_cache(maxsize=3)
def warm(mode):
    x = np.random.default_rng(207).normal(size=(360,8))
    GrowingRouteBoost(n_estimators=1,alignment=mode).fit(x,np.arange(360)%2)


def fit(job):
    t,s,m = job
    # The scorer and the data generator use the same law, including in the exact game.
    with patch.object(ref,"terms",terms),patch.object(ref,"sample",sample):
        if m in ref.lock.old.LIBS:
            return ref.fit(job)
        warm(m)
        model = GrowingRouteBoost(n_estimators=ref.CAP,random_state=s,alignment=m)
        with patch.object(ref,"estimator",lambda *a,**kw:model):
            row = ref.fit((t,s,"shared"))
        return dict(row,model=m,aligned=model.aligned_counts_.tolist())


def tables(rows):
    for k,r in zip(jobs(),rows,strict=True):
        if k!=(r["case"],r["seed"],r["model"]) or max(r["rounds"])>ref.CAP:
            raise ValueError(k)
    df = pd.DataFrame(rows)
    if (df.groupby(["case","seed"])[["game","data","noise","zero","bayes"]].nunique()!=1).any().any():
        raise ValueError("Unpaired design")
    df["modified"] = df.aligned.map(lambda a:float(sum(a)) if isinstance(a,list) else np.nan)
    means = df.drop(columns="seed").groupby(["case","model"],as_index=False).mean(numeric_only=True)
    effects = []
    for case in CASES:
        for metric in ("risk","error"):
            v = df[df.case==case].pivot(index="seed",columns="model",values=metric)
            for name in MODELS[1:]:
                d = v.hybrid-v[name]
                pm = ref.student.ppf(1.-.025/8,len(d)-1)*d.std()/np.sqrt(len(d))
                effects.append(dict(case=case,metric=metric,rival=name,delta=d.mean(),low=d.mean()-pm,
                                    high=d.mean()+pm,wins=int((d< -1.e-12).sum()),losses=int((d>1.e-12).sum())))
    return dict(means=means,effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
