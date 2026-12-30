"""221. Discovering expert switches, with a noise and an additive control."""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

from boostpaths.switch_paths.screen import search,confirm,build
from boostpaths.scale_paths.trajectory import _encode,prepare,predict
from research.switch222 import run as paired

OUT = Path("results/221")
source,old = paired.source,paired.old
CASES = ("silent","sum","noise")
SEEDS = tuple(range(221011,221139))


def signature():
    if paired.signature()!=json.loads((paired.OUT/"protocol.json").read_bytes()):
        raise ValueError("222 freeze changed")
    files = ("research/switch221/plan.md","research/switch221/run.py","results/222/protocol.json",
             "research/conditional219/run.py")
    return dict(order=list(CASES),seeds=list(SEEDS),models=list(paired.NEW),
                files={f:source.hash_file(f) for f in files})


def jobs():
    return [(t,s) for s in SEEDS for t in CASES]


def fit(job):
    t,s = job
    (x,y,z,yt,tr,v,g),idx,truth = old.sample("silent",s)
    if t!="silent":
        oracle = np.zeros(len(x)+len(z))
        if t=="sum":
            oracle = .7*np.where(np.vstack([x,z])[:,idx[4:]]>0.,1.,-1.).sum(axis=1)
        y = (np.random.default_rng([s,221,CASES.index(t)]).random(len(x))<expit(oracle[:len(x)])).astype(int)
        truth = oracle[len(x):]
    enc = prepare(x[tr],96)
    valid,test = _encode(x[v],enc[1]),_encode(z,enc[1])
    out = {}
    for mode in paired.NEW:
        rule = search(enc,y[tr],g,s,mode)
        if rule is None:
            raise ValueError("Unexpected empty screen")
        check = confirm(rule,valid,y[v])
        tree = build(rule,enc,y[tr])
        f = predict(tree,test)
        loss = float(np.mean(np.logaddexp(0.,f)-expit(truth)*f))
        pair = {rule.left.column,rule.right.column}==set(idx[4:])
        found = set(rule.columns)==set(idx[:4])
        choice = np.where(rule.regime(test)>0,rule.left.column,rule.right.column)
        correct = np.where(np.where(z[:,idx[:4]]>0.,1.,-1.).prod(axis=1)>0.,idx[4],idx[5])
        out[mode] = dict(rule=asdict(rule),**check,pair=int(pair),found=int(found),both=int(pair and found),
                         error=float(np.mean(choice!=correct)),risk=loss,
                         guarded=loss if check["passed"] else float(np.log(2.)),pred=source.digest(f))
    return dict(case=t,seed=s,inputs=source.digest(x,z),data=source.digest(x,y,z,truth,tr,v),
                fields=idx.tolist(),records=out)


def tables(rows):
    points = []
    for job,r in zip(jobs(),rows,strict=True):
        if job!=(r["case"],r["seed"]):
            raise ValueError(job)
        for m in paired.NEW:
            entry = r["records"][m]
            points.append(dict(case=r["case"],model=m,seed=r["seed"],**{k:entry[k] for k in
                               ("pair","found","both","error","disagree","passed","risk","guarded")}))
    df = pd.DataFrame(points)
    if pd.DataFrame(rows).groupby("seed").inputs.nunique().max()!=1:
        raise ValueError("Inputs not matched")
    return dict(tasks=df,means=df.drop(columns="seed").groupby(["case","model"],as_index=False).mean())


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
