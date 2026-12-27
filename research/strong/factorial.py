"""Balanced four-factor comparison on the 336 base splits in study 054."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from numba import njit
from scipy.special import expit
from boostpaths import direction

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"direction"
sys.path.insert(0,str(OLD))
import real_data

RUNS=HERE/"factorial_runs.csv"
META=HERE/"factorial_inputs.json"
CELLS=tuple(product((0,1),repeat=4))


@njit(cache=True)
def score(g,h):
    return .5*g*(g/(h+3.))


@njit(cache=True)
def split(x, order, rows, which, node, nnode, g, h, sg, sh, random_cut, draws, t):
    """For lambda zero, disjoint leaf gains add. Ties use scan order."""
    parent=score(sg,sh)
    best=parent
    col,cut=-1,0.
    for j in range(x.shape[1]):
        left,gl,hl=0,0.,0.
        if random_cut:
            lo=hi=x[rows[0],j]
            for k in range(1,nnode):
                v=x[rows[k],j]
                lo,hi=min(v,lo),max(v,hi)
            if lo==hi:
                continue
            u=draws[t,node,j]
            threshold=(1.-u)*lo+u*hi
            for k in range(nnode):
                i=rows[k]
                if x[i,j]<=threshold:
                    left+=1
                    gl+=g[i]
                    hl+=h[i]
            if min(left,nnode-left)>=6:
                q=score(gl,hl)+score(sg-gl,sh-hl)
                if q>best+1.e-12:
                    best,col,cut=q,j,threshold
        else:
            prev=0.
            for i in order[j]:
                if which[i]!=node:
                    continue
                value=x[i,j]
                if left>=6 and prev<value:
                    q=score(gl,hl)+score(sg-gl,sh-hl)
                    if q>best+1.e-12:
                        mid=.5*prev+.5*value
                        if mid>=value or mid<prev:
                            mid=prev
                        best,col,cut=q,j,mid
                left+=1
                if left>nnode-6:
                    break
                gl+=g[i]
                hl+=h[i]
                prev=value
    return col,cut


@njit(cache=True)
def fit_path(x,y,query,order,depth,newton,random_cut,draws,initial,steps):
    """Recursively grow per-node splits using training rows, then score query."""
    n,m=len(y),len(query)
    z=np.full(n,initial)
    test=np.full(m,initial)
    train_path=np.empty((len(steps),n))
    test_path=np.empty((len(steps),m))
    splits=np.empty(len(steps),dtype=np.int64)
    g,h=np.empty(n),np.empty(n)
    rows=np.empty(n,dtype=np.int32)
    which=np.empty(n,dtype=np.int32)
    size=2**(depth+1)-1
    cols=np.empty(size,dtype=np.int32)
    cuts=np.empty(size)
    weights=np.empty(size)
    count=np.empty(size,dtype=np.int32)
    cursor,total=0,0
    stopped=False
    for t in range(steps[-1]):
        if not stopped:
            for i in range(n):
                p=1./(1.+np.exp(-z[i]))
                g[i]=p-y[i]
                h[i]=p*(1.-p) if newton else .25
            count.fill(0)
            count[0]=n
            which.fill(0)
            max_weight=0.
            for node in range(size):
                if not count[node]:
                    continue
                nn,sg,sh=0,0.,0.
                for i in range(n):
                    if which[i]==node:
                        rows[nn]=i
                        nn+=1
                        sg+=g[i]
                        sh+=h[i]
                col,cut=-1,0.
                if nn>=12 and node<2**depth-1:
                    col,cut=split(x,order,rows,which,node,nn,g,h,sg,sh,random_cut,draws,t)
                cols[node],cuts[node]=col,cut
                if col<0:
                    weights[node]=-sg/(sh+3.)
                    max_weight=max(max_weight,abs(weights[node]))
                else:
                    total+=1
                    for k in range(nn):
                        i=rows[k]
                        child=2*node+1+int(x[i,col]>cut)
                        which[i]=child
                        count[child]+=1
            if max_weight<=1.e-14:
                stopped=True
            else:
                for i in range(n):
                    z[i]+=.1*weights[which[i]]
                for i in range(m):
                    node=0
                    while cols[node]>=0:
                        node=2*node+1+int(query[i,cols[node]]>cuts[node])
                    test[i]+=.1*weights[node]
        if t+1==steps[cursor]:
            train_path[cursor]=z
            test_path[cursor]=test
            splits[cursor]=total
            cursor+=1
    return train_path,test_path,splits


def loss(z,y):
    return np.mean(np.logaddexp(0.,z)-y*z)


def predict(x,y,query,seed):
    steps=np.array([64,256])
    x,y,query=[np.ascontiguousarray(v,float) for v in (x,y,query)]
    order=np.ascontiguousarray(np.argsort(x.T,axis=1,kind="stable"))
    initial=np.log((y.sum()+.5)/(len(y)-y.sum()+.5))
    draws=np.random.default_rng(seed).random((256,63,x.shape[1]))
    paths=np.empty((len(query),16))
    info={}
    for d,h,s in product((0,1),repeat=3):
        train,test,splits=fit_path(x,y,query,order,(2,6)[d],h,s,draws,initial,steps)
        assert loss(train[1],y)<=loss(train[0],y)+1.e-11
        for l in (0,1):
            i=CELLS.index((d,l,h,s))
            paths[:,i]=test[l]
            info[i]=dict(train_loss=loss(train[l],y),splits=int(splits[l]))
    assert np.isfinite(paths).all()
    return paths,info


def one(job):
    series,task,r,B,x,y,tr,te,folds,seed=job
    assert series=="base" and B==128 and len(folds)==3
    assert len(tr)==B and not np.intersect1d(tr,te).size
    x,y,xt,yt=x[tr],y[tr].astype(float),x[te],y[te].astype(float)
    oof=np.full((B,16),np.nan)
    for k,(a,b) in enumerate(folds):
        assert np.array_equal(np.sort(np.r_[a,b]),np.arange(B))
        assert np.isnan(oof[b]).all()
        oof[b],_=predict(x[a],y[a],x[b],seed+k*8192)
    assert np.isfinite(oof).all()
    test,stats=predict(x,y,xt,seed+3*8192)
    meta=dict(task=task,repeat=r,B=B,seed=seed,train_hash=real_data.index_hash(tr),
              test_hash=real_data.index_hash(te))
    records=[]
    for i,(d,l,h,s) in enumerate(CELLS):
        with warnings.catch_warnings(record=True) as events:
            warnings.simplefilter("always")
            a,b=direction.calibration_params(oof[:,i],y)
            assert all("Refining affine" in str(e.message) for e in events)
        raw=test[:,i]
        cal=a*raw+b
        records.append(dict(**meta,cell="x%d%d%d%d"%(d,l,h,s),D=d,L=l,H=h,S=s,
                            **stats[i],slope=a,intercept=b,refined=len(events),
                            raw=loss(raw,yt),cal=loss(cal,yt),
                            brier_raw=np.mean((expit(raw)-yt)**2),
                            brier_cal=np.mean((expit(cal)-yt)**2)))
    return records


def provenance():
    files=[Path(__file__),HERE/"factorial_design.md",Path(real_data.__file__),
           Path(direction.__file__),Path(direction.__file__).with_name("direction_calibration.py"),
           Path(real_data.b.__file__),OLD/"real_runs.csv",OLD/"real_cat_runs.csv"]
    return {f.name:sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in files}


def run(jobs):
    data=[j for j in real_data.jobs() if j[0]=="base"]
    assert len(data)==336
    sig=provenance()
    # Precompile kernels before child processes access the Numba cache.
    x=np.arange(128,dtype=float).reshape(32,4)
    predict(x,np.arange(32)%2,x[:2],42)
    rows=[]
    with ProcessPoolExecutor(jobs) as pool:
        for i,batch in enumerate(pool.map(one,data),1):
            rows.extend(batch)
            if i%24==0:
                print(i,"/ 336",flush=True)
    assert sig==provenance()
    pd.DataFrame(rows).to_csv(RUNS,index=False,lineterminator="\n")
    META.write_text(json.dumps(sig,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=6)
    args=parser.parse_args()
    run(args.jobs)
