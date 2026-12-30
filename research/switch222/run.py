"""222. Confirmation on fresh samples of the response-switch mechanism."""
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from boostpaths.switch_paths import SwitchRouteBoost
from research.conditional219 import run as old

OUT = Path("results/222")
source,ref = old.source,old.ref
CASES = ("silent","visible","axis")
SEEDS = tuple(range(222011,222027))
NEW = ("switch","marginal","axis")
MODELS = (*NEW,"scaled",*old.LIBS,"hybrid")


def signature():
    if old.signature()!=json.loads((old.OUT/"protocol.json").read_bytes()):
        raise ValueError("219 changed")
    files = ("research/switch222/plan.md","research/switch222/run.py","results/220/manifest.json",
             "results/219/protocol.json",*(f"src/boostpaths/switch_paths/{k}.py" for k in ("__init__","screen","model")))
    return dict(order=list(CASES),seeds=list(SEEDS),models=list(MODELS),primary=CASES[0],
                comparisons=list(MODELS[1:-1]),metrics=["risk","error"],cap=ref.CAP,width=ref.WIDTH,
                n=ref.N,test=ref.TEST,valid=ref.VALID,files={f:source.hash_file(f) for f in files})


def jobs():
    return [(t,s,m) for s in SEEDS for t in CASES for m in MODELS]


@lru_cache(maxsize=3)
def warm(m):
    SwitchRouteBoost(n_estimators=1,screen=m).fit(np.random.default_rng(42).normal(size=(512,8)),np.arange(512)%2)


def fit(job):
    t,s,m = job
    if m not in NEW:
        return old.fit(job)
    warm(m)
    model = SwitchRouteBoost(n_estimators=ref.CAP,random_state=s,screen=m)
    with patch.object(ref,"terms",old.terms),patch.object(ref,"sample",old.sample), \
         patch.object(ref,"estimator",lambda *a,**kw:model):
        r = ref.fit((t,s,"shared"))
    cols = np.random.default_rng([219,s,old.CASES.index(t)]).permutation(ref.WIDTH)[:6]
    proposal = model.switch_["proposal"]
    correct = False
    if proposal is not None:
        correct = (set(cols[:1 if t=="axis" else 4])==set(proposal["columns"])
                   and set(cols[4:])=={proposal["left"]["column"],proposal["right"]["column"]})
    index = model.switch_index_
    return dict(r,model=m,info=model.switch_,original=model.original_loss_.tolist(),index=index,
                kept=int(index is not None),passed=int(model.switch_["passed"]),found=int(correct),
                weight=float(model.weights_[index]) if index is not None else 0.)


def tables(rows):
    records = {k:r for k,r in zip(jobs(),rows,strict=True)}
    for (t,s,m),r in records.items():
        if (t,s,m)!=(r["case"],r["seed"],r["model"]) or max(r["rounds"])>ref.CAP:
            raise ValueError((t,s,m))
        if m=="catboost" and r["stages"]!=["search"]*6+["refit"]*6:
            raise ValueError("CatBoost configuration")
        if m in NEW and not r["kept"]:
            base = records[t,s,"scaled"]
            if any(r[k]!=base[k] for k in ("pred","phi","rounds","weights")):
                raise ValueError("Changed fallback")
    wanted = ("case","seed","model","risk","observed","error","bayes","noise","exact","off",
              "kept","passed","found","weight","cpu")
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
                d = v.switch-v[name]
                pm = ref.student.ppf(1.-.025/12,len(d)-1)*d.std()/np.sqrt(len(d))
                effects.append(dict(case=case,metric=metric,rival=name,delta=d.mean(),low=d.mean()-pm,
                                    high=d.mean()+pm,wins=int((d< -1.e-12).sum()),losses=int((d>1.e-12).sum())))
    return dict(means=means,effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
