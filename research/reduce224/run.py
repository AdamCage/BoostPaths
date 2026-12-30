"""224. Matched-size label and sample ablations versus off-the-shelf deferral."""
from dataclasses import asdict, replace
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from boostpaths.switch_paths import screen
from boostpaths.scale_paths.trajectory import _encode, prepare
from research.switch221 import run as ref

OUT = Path("results/224")
SEEDS = tuple(range(224011,224075))
LIBS = ("catboost","lightgbm","xgboost")
PARITY = ("D_AR","D_R","all_AR","all_R")
MODELS = (*PARITY, *(f"{name}_{d}" for name in LIBS for d in (4,8)))
source = ref.source


def signature():
    if ref.signature()!=json.loads((ref.OUT/"protocol.json").read_bytes()):
        raise ValueError("221 freeze changed")
    files = ("research/reduce224/plan.md","research/reduce224/run.py","results/221/protocol.json",
             "results/222/runs.jsonl","results/223/runs.jsonl","research/switch221/related.md")
    return dict(order=list(SEEDS),models=list(MODELS),primary=MODELS[0],metric="error",
                files={p:source.hash_file(p) for p in files})


def jobs():
    return SEEDS


def library(name,depth,seed):
    options = dict(learning_rate=.1,random_state=seed,n_estimators=128,max_depth=depth)
    if name=="catboost":
        return CatBoostClassifier(**options,thread_count=1,allow_writing_files=False,verbose=False)
    if name=="lightgbm":
        return LGBMClassifier(**options,n_jobs=1,verbosity=-1,num_leaves=2**depth,force_col_wise=True)
    if name=="xgboost":
        return XGBClassifier(**options,n_jobs=1,tree_method="hist")
    raise ValueError(name)


def search(encoded,experts,cols,train,grad,orient,target):
    # Same shortlist as switch_paths.screen.search, now crossing target and rows.
    grid,_,sizes,coords = encoded
    h = np.ones(len(grad))
    terms = screen.candidates(len(cols))
    best,winner = 0.,None
    for anchor in (8,5,11):
        shifted = coords if anchor==8 else coords+(8-anchor)
        values = screen.scores(*screen.packed(grid,shifted,cols,train,grad,h),terms,len(train),4.)
        start = 0
        for n in range(1,5):
            stop = start+comb(len(cols),n)
            for i in np.argsort(-values[start:stop],kind="stable")[:8]+start:
                used = cols[terms[i,:n]]
                cuts = np.array([np.searchsorted(coords[c,:sizes[c]],anchor) for c in used])
                if np.any((cuts==0)|(cuts==sizes[used])):
                    continue
                value,used,cuts = screen.grow(grid,sizes,cols,train,grad,h,4.,used,cuts)
                if value>best:
                    best = value
                    winner = screen.Rule(*experts,tuple(map(int,used)),tuple(map(int,cuts)),1)
            start = stop
    if winner is None or not len(orient):
        raise ValueError("Missing candidate or orientation")
    sign = winner.regime(grid)[orient]
    return replace(winner,orientation=1 if target[orient]@sign>=0. else -1)


def bits(mask):
    return np.packbits(mask).tobytes().hex()


def fit(seed):
    (x,y,z,_,tr,_,g),idx,_ = ref.old.sample("silent",seed)
    x,y = x[tr],y[tr]
    enc = prepare(x,96)
    grid,cuts,sizes,_ = enc
    test = _encode(z,cuts)
    rows = np.random.default_rng([seed,221]).permutation(len(y))
    a,b = screen.pair(grid,sizes,y,g,rows)
    av,bv = a.apply(grid),b.apply(grid)
    cols = np.flatnonzero((sizes>=2)&(g!=a.column)&(g!=b.column))
    if len(cols)!=22:
        raise ValueError("Unexpected width")
    d = av!=bv
    focus = rows[d[rows]]
    random = np.random.default_rng([seed,224]).permutation(len(y))[:len(focus)]
    r = 2.*y-1.
    target = r*av
    truth = np.where(z[:,idx[:4]]>0.,1.,-1.).prod(axis=1)>0.
    choices,rules = {},{}
    for name in PARITY:
        sample = focus if name.startswith("D") else random
        grad = target if name.endswith("_AR") else r
        rule = search(enc,(a,b),cols,sample,grad,sample[d[sample]],target)
        if name=="D_AR" and rule!=screen.search(enc,y,g,seed):
            raise ValueError("Changed original search")
        choices[name] = bits(rule.regime(test)>0)
        rules[name] = asdict(rule)
    x0,z0 = np.ascontiguousarray(x[focus][:,cols]),np.ascontiguousarray(z[:,cols])
    y0 = (target[focus]>0).astype(np.int32)
    for name in MODELS[len(PARITY):]:
        lib,depth = name.split("_")
        m = library(lib,int(depth),seed).fit(x0,y0)
        if lib=="lightgbm":
            prob = m.booster_.predict(z0,num_threads=1)
        elif lib=="catboost":
            prob = m.predict_proba(z0,thread_count=1)[:,1]
        else:
            prob = m.predict_proba(z0)[:,1]
        choices[name] = bits(prob>.5)
    result = dict(seed=seed,inputs=source.digest(x,y,z),fields=idx.tolist(),truth=bits(truth),
                  experts=[a.column,b.column],sample_size=len(focus),common=int(d[random].sum()),
                  focus=bits(d),sample=bits(np.isin(np.arange(len(y)),random)),
                  reduced=source.digest(x0,y0,z0),rules=rules,choices=choices)
    return json.loads(source.encode(result))


def decode(value):
    return np.unpackbits(np.frombuffer(bytes.fromhex(value),dtype=np.uint8)).astype(bool)


def tables(rows):
    tasks = []
    for seed,r in zip(SEEDS,rows,strict=True):
        if r["seed"]!=seed:
            raise ValueError("Order")
        v,w = r["fields"][4:]
        a,b = r["experts"]
        expected = np.where(decode(r["truth"]),v,w)
        for name in MODELS:
            choices = np.where(decode(r["choices"][name]),a,b)
            found = None
            if name in PARITY:
                found = int({a,b}=={v,w} and set(r["rules"][name]["columns"])==set(r["fields"][:4]))
            tasks.append(dict(seed=seed,model=name,error=float(np.mean(choices!=expected)),found=found))
    frame = pd.DataFrame(tasks)
    wide = frame.pivot(index="seed",columns="model",values="error")
    critical = t.ppf(1.-.025/(len(MODELS)-1),len(SEEDS)-1)
    means = []
    for name in MODELS:
        diff = wide.D_AR-wide[name]
        h = critical*diff.std()/np.sqrt(len(diff))
        found = frame[frame.model==name].found.sum(min_count=1)
        means.append(dict(model=name,error=wide[name].mean(),found=found,
                          delta=diff.mean(),low=diff.mean()-h,high=diff.mean()+h,
                          wins=int((diff<0).sum()),losses=int((diff>0).sum())))
    return dict(tasks=frame,means=pd.DataFrame(means))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
