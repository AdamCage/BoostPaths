"""198. Compare median, coarse and refined cut locations in all five known mechanisms."""
import json
from pathlib import Path
from unittest.mock import patch

from research.truth197 import run as ref
from boostpaths.aligned_routes import AlignedRouteBoost
import numpy as np
import pandas as pd

OUT = Path("results/198")
source = ref.source
MODES = ("off","coarse","refine")


def signature():
    if json.loads((ref.OUT/"protocol.json").read_bytes())!=ref.signature():
        raise ValueError("197 signature")
    files = ("research/align198/run.py","research/align198/plan.md","src/boostpaths/route_alignment.py",
             "src/boostpaths/aligned_routes.py","results/197/protocol.json","results/197/runs.jsonl")
    return dict(order=list(ref.CASES),seeds=list(ref.SEEDS),models=list(MODES),cap=ref.CAP,
                files={p:source.hash_file(p) for p in files})


def jobs():
    return [(t,s,m) for s in ref.SEEDS for t in ref.CASES for m in MODES]


def fit(job):
    t,s,m = job
    ref.lock.warm("evidence")
    model = AlignedRouteBoost(alignment=m,n_estimators=ref.CAP,random_state=s)
    # Compile threshold kernels before the measured fit.
    if m!="off":
        x = np.random.default_rng(198).normal(size=(320,6))
        AlignedRouteBoost(n_estimators=1,alignment=m).fit(x,np.arange(320)%2)
    with patch.object(ref,"estimator",lambda *a,**kw:model):
        r = ref.fit((t,s,"shared"))
    r.update(model=m,aligned=model.aligned_counts_.tolist())
    return r


def aggregate(rows,models):
    df = pd.DataFrame(rows)
    if (df.groupby(["case","seed"])[["game","data","noise","zero","bayes"]].nunique()!=1).any().any():
        raise ValueError("Unpaired design")
    df["modified"] = df.aligned.map(lambda a:float(sum(a)) if isinstance(a,list) else np.nan)
    means = df.drop(columns="seed").groupby(["case","model"],as_index=False).mean(numeric_only=True)
    effects = []
    for case in df.case.unique():
        for metric in ("risk","error"):
            v = df[df.case==case].pivot(index="seed",columns="model",values=metric)
            for name in models:
                d = v.refine-v[name]
                pm = ref.student.ppf(1.-.025/8,len(d)-1)*d.std()/np.sqrt(len(d))
                effects.append(dict(case=case,metric=metric,rival=name,delta=d.mean(),low=d.mean()-pm,
                                    high=d.mean()+pm,wins=int((d< -1.e-12).sum()),losses=int((d>1.e-12).sum())))
    return dict(means=means,effects=pd.DataFrame(effects))


def tables(rows):
    previous = list(map(json.loads,(ref.OUT/"runs.jsonl").read_bytes().splitlines()))
    frozen = {(r["case"],r["seed"]):r for r in previous if r["model"]=="shared"}
    for key,r in zip(jobs(),rows,strict=True):
        t,s,m = key
        if key!=(r["case"],r["seed"],r["model"]) or any(n for j,n in enumerate(r["aligned"]) if j not in (1,5)):
            raise ValueError(key)
        if m=="off":
            old = frozen[t,s]
            if any(old[k]!=r[k] for k in old.keys()-{"cpu","model"}) or any(r["aligned"]):
                raise ValueError(("197 control",key))
        else:
            previous.append(r)
    return aggregate(previous,(*ref.MODELS,"coarse"))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
