"""217. Fresh balanced draws for the reverse-order hypothesis."""
from math import comb
from pathlib import Path
import json
import numpy as np
import pandas as pd

from research.share215 import run as old
from boostpaths.projected_paths.kernel import integrate

OUT = Path("results/217")
source,jobs = old.source,old.jobs
HEAD = [0,1,3,7,15]


def signature():
    if old.signature()!=json.loads((old.OUT/"protocol.json").read_bytes()):
        raise ValueError("215 changed")
    files = ("research/revisit217/plan.md","research/revisit217/run.py","results/215/protocol.json",
             "results/215/effects.csv","src/boostpaths/projected_paths/kernel.py")
    return dict(primary=["reverse",2048],alpha=.05,seed=217,order=list(old.LAWS),counts=list(old.SIZES),
                repeats=old.REPS,files={f:source.hash_file(f) for f in files})


def fit(job):
    law,m,j = job
    theta = old.effect(law)
    seq = [217,old.LAWS.index(law),m,j]
    counts = np.random.default_rng(seq).binomial(m,.5+.25*theta)
    common = old.IDS,old.DEPTH,counts-.5*m,np.full(256,.25*m),4.,.5,.5
    def score(step):
        return dict(mse=float(np.mean((step-theta)**2)),
                    loss=float(np.mean(np.logaddexp(0.,step)-(.5+.25*theta)*step)))
    base = old.estimate(*common,True,0)[0]
    prev = old.estimate(*common,True,-1)
    result = dict(local=score(base))
    for label,free in (("prefix",False),("free",True)):
        step,q,a,z,p,w = integrate(*common,np.zeros((0,0)),np.zeros(0,np.int64),True,free)
        r = score(step)
        if not free and (np.max(abs(prev[0]-step))>1.e-10 or np.max(abs(prev[-1]-w))>1.e-10
                         or abs(prev[-2]-z)>1.e-10 or abs(score(prev[0])["loss"]-r["loss"])>1.e-10):
            raise ValueError("215 prefix")
        result[label] = dict(**r,level=p.tolist(),weights=w.tolist())
    return dict(law=law,m=m,j=j,counts=counts.astype(np.uint8).tobytes().hex(),results=result)


def tables(rows):
    summaries,primary = [],[]
    for job,r in zip(jobs(),rows,strict=True):
        if job!=(r["law"],r["m"],r["j"]):
            raise ValueError(job)
    for law in old.LAWS:
        for m in old.SIZES:
            records = [r["results"] for r in rows if (r["law"],r["m"])==(law,m)]
            changes = [sum(w for i,w in enumerate(r["free"]["weights"]) if i not in HEAD) for r in records]
            for metric in ("mse","loss"):
                arrays = {model:np.array([r[model][metric] for r in records]) for model in records[0]}
                d = arrays["free"]-arrays["prefix"]
                wins = int(sum(d< -1.e-12))
                summaries.append(dict(law=law,n=256*m,metric=metric,**{k:x.mean() for k,x in arrays.items()},
                                      delta=d.mean(),se=d.std(ddof=1)/np.sqrt(old.REPS),wins=wins,
                                      returns=np.mean(changes),shared=np.mean([sum(r["free"]["level"]) for r in records])))
                if (law,256*m,metric)==("reverse",2048,"mse"):
                    p = sum(comb(old.REPS,k) for k in range(wins,old.REPS+1))/2**old.REPS
                    primary.append(dict(wins=wins,trials=old.REPS,p=p,delta=d.mean(),passed=bool(p<.05 and d.mean()<0)))
    return dict(means=pd.DataFrame(summaries),primary=pd.DataFrame(primary))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
