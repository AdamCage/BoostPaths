"""After-fit diagnostic for RMS of the three-member mean. Only fresh 054 splits."""
import os
for v in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v]="1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from boostpaths import symmetric as m
import fresh_data

HERE=Path(__file__).resolve().parent
RUNS=HERE/"aggregate_runs.csv"
META=HERE/"aggregate_inputs.json"
MODES=("base","angle","shuffle")
ALL=MODES+("scaled_angle","scaled_shuffle")
KEY=["task","repeat","B","seed","train_hash","test_hash","fallback"]


def norm(v):
    return np.sqrt(np.mean(v**2,axis=0))


def average(paths,x,steps):
    return sum(p.margins(x,steps) for p in paths)/len(paths)


def increments(paths,x):
    margin=average(paths,x,np.arange(1,m.SELECTED.rounds+1))
    return np.diff(margin,axis=1,prepend=np.full((len(x),1),paths[0].init))


def fold(x,y,query,seed,stats):
    g=m._fit_group(x,y,seed,m.SELECTED,3,MODES,17,1.)
    target=norm(increments(g["base"],x))
    z={}
    for k in MODES:
        paths=g[k]
        z[k]=average(paths,query,[512])[:,0]
        if k=="base":
            continue
        actual=norm(increments(paths,x))
        assert np.array_equal(target[:16],actual[:16])
        assert not np.any((actual==0)&(target>0))
        ratio=np.divide(target,actual,out=np.ones_like(actual),where=actual!=0)
        fixed=[replace(p,values=p.values*ratio[:,None]) for p in paths]
        # Verify norms on the actual rescaled trees, not just by algebra.
        error=np.max(abs(norm(increments(fixed,x))-target))
        assert error<1.e-12
        z["scaled_"+k]=average(fixed,query,[512])[:,0]
        if len(query)<128:
            # Independent check of scaled evaluation logits via full prefixes.
            ref=paths[0].init+increments(paths,query)@ratio
            np.testing.assert_allclose(z["scaled_"+k],ref,rtol=0.,atol=2.e-12)
        stats[k].append(dict(maxerr=error,before=abs(actual[16:]-target[16:]).mean(),
                             lo=ratio[16:].min(),hi=ratio[16:].max(),
                             mult=ratio[16:].mean(),steps=len(target)-16,
                             zeros=(actual[16:]==0).sum()))
    return z


def train(x,y,query,seed,folds):
    if not folds:
        assert np.bincount(y.astype(int),minlength=2).min()<3
        z=np.full(len(query),np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
        return {p+k:z for p in ("","cal_") for k in ALL},{}
    oof={k:np.full(len(y),np.nan) for k in ALL}
    stats={k:[] for k in MODES[1:]}
    for i,(a,v) in enumerate(m._folds(x,y,seed,folds)):
        out=fold(x[a],y[a],x[v],seed+i*8192,stats)
        for k in ALL:
            oof[k][v]=out[k]
    pred=fold(x,y,query,seed+3*8192,stats)
    for k in ALL:
        a,b=m.calibration_params(oof[k],y)
        pred["cal_"+k]=a*pred[k]+b
    audit={}
    for k,log in stats.items():
        for label,op in [("steps",sum),("zeros",sum),("maxerr",max),("before",np.mean),
                         ("lo",min),("hi",max),("mult",np.mean)]:
            audit[k+"_"+label]=op([v[label] for v in log])
    return pred,audit


def one(job):
    family,task,r,B,x,y,tr,te,folds,seed=job
    assert family=="fresh" and len(tr)==B==128 and not np.intersect1d(tr,te).size
    X,Y=m._data(x[tr],y[tr],False)
    p,a=train(X,Y,x[te],seed,folds)
    row=dict(task=task,repeat=r,B=B,seed=seed,train_hash=fresh_data.index_hash(tr),
             test_hash=fresh_data.index_hash(te),fallback=int(not folds),**a)
    for k,z in p.items():
        row[k]=float(np.mean(np.logaddexp(0.,z)-y[te]*z))
    return row


def signature():
    files=[Path(__file__),Path(fresh_data.__file__),HERE/"fresh_runs.csv",
           HERE/"aggregate_design.md",Path(m.__file__)]
    files.extend(Path(m.__file__).with_name(k+".py") for k in
                 ("direction","direction_kernel","direction_calibration","symmetric_kernel"))
    return {f.name:sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in files}


if __name__=="__main__":
    assert m.SELECTED==m.Profile(3,3,1.,512)
    sig=signature()
    jobs=list(fresh_data.jobs())
    assert len(jobs)==168
    rows=[]
    with ProcessPoolExecutor(2) as pool:
        for i,row in enumerate(pool.map(one,jobs),1):
            rows.append(row)
            if i%24==0:
                print(i,"/ 168",flush=True)
    assert sig==signature()
    pd.DataFrame(rows).to_csv(RUNS,index=False,lineterminator="\n")
    META.write_text(json.dumps(sig,indent=2)+"\n",encoding="utf-8")
