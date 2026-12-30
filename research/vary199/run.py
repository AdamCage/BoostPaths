"""199. Test the frozen alignment heuristic with independent coordinate shifts."""
import json
from pathlib import Path
from unittest.mock import patch

from research.align198 import run as aligned
import numpy as np
from scipy.special import expit

ref,source = aligned.ref,aligned.source
OUT = Path("results/199")
CASES = ("varying","mixed","main")
SEEDS = tuple(range(199011,199027))
MODELS = ("refine","shared","coarse",*ref.lock.old.LIBS)


def signature():
    if aligned.signature()!=json.loads((aligned.OUT/"protocol.json").read_bytes()):
        raise ValueError("198 signature")
    files = ("research/vary199/plan.md","research/vary199/run.py","results/198/protocol.json")
    return dict(order=list(CASES),seeds=list(SEEDS),models=list(MODELS),cap=ref.CAP,
                files={p:source.hash_file(p) for p in files})


def jobs():
    return [(t,s,m) for s in SEEDS for t in CASES for m in MODELS]


def terms(case,cols):
    if case=="main":
        return [(.75,[int(c)]) for c in cols[:4]]
    if case=="mixed":
        return [(1.5,cols[:4])]+[(.65,[int(c)]) for c in cols[4:8]]
    if case=="varying":
        return [(1.5,cols[:4]),(1.25,cols[:5])]
    raise ValueError(case)


def sample(case,seed):
    rng = np.random.default_rng(seed)
    cols = rng.permutation(ref.WIDTH)[:8]
    thresholds = rng.uniform(-.65,.65,size=ref.WIDTH)
    x = rng.normal(size=(ref.N+ref.TEST,ref.WIDTH))-thresholds
    f = sum(v*np.where(x[:,j]>0.,1.,-1.).prod(axis=1) for v,j in terms(case,cols))
    y = (rng.random(len(x))<expit(f)).astype(int)
    return (x[:ref.N],y[:ref.N],x[ref.N:],y[ref.N:],np.arange(ref.N-ref.VALID),
            np.arange(ref.N-ref.VALID,ref.N),np.arange(ref.WIDTH)),cols,f[ref.N:]


def fit(job):
    # The common scorer needs these laws for both the analytic game and its permutation control.
    with patch.object(ref,"terms",terms),patch.object(ref,"sample",sample):
        return aligned.fit(job) if job[2] in ("refine","coarse") else ref.fit(job)


def tables(rows):
    for key,r in zip(jobs(),rows,strict=True):
        if (key!=(r["case"],r["seed"],r["model"]) or max(r["rounds"])>ref.CAP or
                r["model"]=="catboost" and r["stages"]!=["search"]*6+["refit"]*6):
            raise ValueError(key)
    return aligned.aggregate(rows,MODELS[1:])


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
