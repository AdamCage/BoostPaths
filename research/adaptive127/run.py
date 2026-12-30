"""Ablate conditional split search on matched synthetic draws."""
from pathlib import Path
import time

from research.joint115 import run as source
from research.geometry110 import panel
from boostpaths.adaptive_split import AdaptiveSplitBoost
from boostpaths.joint import PairedPredicateBoost
from boostpaths.geometry import GeometryBoost
import numpy as np
import pandas as pd

OUT = Path("results/127")
PARITY = {"narrow":(12,0.),"wide":(100,0.),"weak":(100,.08)}
ARMS = {"adaptive":{}, "axis":dict(mode="axis"), "single":dict(mode="single"),
        "reuse":dict(guard=False), "unshrunk":dict(shrink=0.), "forget":dict(replay=False),
        "free":dict(penalty=0.), "pair":{}, "geometry":{}}
SEEDS = list(range(127021,127029))


def estimator(name,seed):
    cls = {"pair":PairedPredicateBoost,"geometry":GeometryBoost}.get(name,AdaptiveSplitBoost)
    args = dict(ARMS[name])
    if name=="geometry":
        args["depth"] = 4
    return cls(n_estimators=64,learning_rate=.10,l2=2.,random_state=seed,**args)


def signature():
    files = ("research/adaptive127/plan.md","research/adaptive127/run.py","src/boostpaths/adaptive_split.py",
             "src/boostpaths/adaptive_kernel.py","research/geometry110/panel.py","results/126/manifest.json")
    return dict(models={name:estimator(name,0).get_params() for name in ARMS},seeds=SEEDS,
                prior=source.signature(),sources={p:source.hash_file(p) for p in files})


def jobs():
    return [(t,s,k) for t in (list(PARITY)+panel.tasks()) for s in SEEDS for k in ARMS]


def fit(job):
    task,seed,name = job
    if task in PARITY:
        width,u = PARITY[task]
        x,y,test,p,_ = source.design(width,seed,u)
    else:
        x,y,test,_,p = panel.load_split(task,seed)
    t = time.process_time()
    model = estimator(name,seed).fit(x,y)
    cpu = time.process_time()-t
    f = model.decision_function(test)
    base,phi = model.explain(test[:8],reference=x[0],groups=np.arange(x.shape[1])%4)
    error = float(np.max(abs(base+phi.sum(1)-f[:8])))
    loss = float(np.mean(np.logaddexp(0.,f)-p*f))
    bayes = float(np.mean(-p*np.log(p)-(1-p)*np.log1p(-p)))
    multi,continued,paired,sizes = 0,0,0,0
    factors = []
    for tree in model.estimators_:
        counts = tree.kind
        sizes += int((counts>0).sum())
        multi += int((counts>1).sum())
        if hasattr(tree,"scores"):
            continued += int((counts[:-1]>1).sum())
            paired += int(tree.paired)
            factors.extend(tree.scores[:,3])
        else:
            for i in np.flatnonzero(counts>1):
                continued += int(any(counts[2*i+1:2*i+3]))
    return dict(task=task,seed=seed,model=name,cpu=cpu,risk=loss,bayes=bayes,excess=loss-bayes,
                multi=multi,continued=continued,paired=paired,size=sizes,error=error,
                scale=float(np.mean(factors)) if factors else None,
                data_hash=source.digest(x,y,test,p),raw_hash=source.digest(f))


def tables(rows):
    if [(r["task"],r["seed"],r["model"]) for r in rows]!=jobs():
        raise ValueError("Missing or repeated fits")
    inputs = {}
    for r in rows:
        k = r["task"],r["seed"]
        if (inputs.setdefault(k,r["data_hash"])!=r["data_hash"] or not r["error"]<1e-8
                or not -1e-12<=r["excess"]<np.inf or not 0<=r["continued"]<=r["multi"]<=r["size"]
                or (r["model"]=="axis" and r["multi"]) or (r["model"]=="single" and r["paired"])):
            raise ValueError(f"Invalid record {k}")
    frame = pd.DataFrame(rows)
    metrics = ["risk","excess","bayes","multi","continued","paired","scale","size","cpu"]
    means = frame.groupby("model",as_index=False)[metrics].mean().sort_values("risk")
    tasks = frame.groupby(["task","model"],as_index=False)[metrics].mean()
    tasks["sd"] = frame.groupby(["task","model"]).risk.std().values
    return dict(tasks=tasks,means=means)


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
