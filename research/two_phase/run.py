"""Execute a predeclared series. Run from repository root with PYTHONPATH=src."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.special import softmax
from sklearn.model_selection import KFold

from boostpaths.phase_model import fit_path, schedule, STEPS
from laws import WORLDS, EXTRA, TASKS, GRID, conditional, empirical, draw, evaluation, weight
from measure import pair_shape, geometry, decompose, local_profile

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1]/"outputs"/"two_phase"
CORE = ("plain","shrink","late","fast","push")
TIMING = ("early","even","all_memory","inertia","damp","slow","reset","frozen","frozen_reset")


def designs(series):
    profiles = WORLDS if series != "stress" else EXTRA
    sizes = [64,128,256,512] if series == "sizes" else [128]
    if series == "main":
        with (HERE/"pilot.csv").open("r",encoding="utf-8") as file:
            reps, = {int(r["selected_R"]) for r in csv.DictReader(file)}
    else:
        reps = {"timing":48,"sizes":64,"stress":32}[series]
    for k,w,n in itertools.product((8,3,2,1),profiles,sizes):
        if series == "timing":
            arms = [(a,t) for t in (17,33,49) for a in CORE]
            arms.extend((a,33) for a in TIMING)
        else:
            arms = [(a,33) for a in (CORE+("short","cv") if series=="main" else CORE)]
        for mode, switch in arms:
            yield series,k,w,n,mode,switch,reps


def cv_stop(x,y,k,seed):
    score = np.zeros(len(GRID))
    for j,(train, val) in enumerate(KFold(3,shuffle=True,random_state=seed).split(x)):
        fold = fit_path(x[train],y[train],x[val],k,"plain",seed+10000000*(j+1))
        score += empirical(fold[GRID,len(train):],y[val]).sum(1)
    return int(GRID[score.argmin()])


def replay(x,y,xt,k,seed,mode,switch):
    """Refit updates with the late split sequence locked to the shrink control."""
    full = np.vstack((x,xt)).astype(np.float32)
    n = len(x)
    maps = []
    def record(t,tree):
        if t > switch:
            maps.append(tree.apply(full))
    path = fit_path(x,y,xt,k,"shrink",seed,switch=switch,observer=record)
    target = np.eye(k)[y] if k>1 else y[:,None]
    for t,leaves in enumerate(maps,switch+1):
        a,b = schedule(mode,t,switch)
        prev = path[t-1,:n]
        resid = target - (softmax(prev,axis=1) if k>1 else prev)
        update = a*(.08*k*resid)+b*(prev-path[t-2,:n])
        value = np.zeros((leaves.max()+1,k))
        for leaf in np.unique(leaves):
            value[leaf] = update[leaves[:n]==leaf].mean(axis=0)
        path[t] = path[t-1]+value[leaves]
    return path


def one_path(x,y,xt,k,mode,seed,switch):
    if mode.startswith("frozen"):
        m = "reset" if mode == "frozen_reset" else "late"
        return replay(x,y,xt,k,seed,m,switch), STEPS
    stop = cv_stop(x,y,k,seed) if mode=="cv" else (switch if mode=="short" else STEPS)
    path = fit_path(x,y,xt,k,"plain" if mode=="cv" else mode,seed,switch=switch)
    if stop < STEPS:
        path[stop+1:] = path[stop]
    return path,stop


def experiment(key, *, keep_curves=True):
    series,k,world,n,mode,switch,reps = key
    assert reps%2==0 and (STEPS-switch)%16==0
    test = evaluation(series,k,world)
    meta = dict(series=series,k=k,world=world,n=n,mode=mode,switch=switch,R=reps)
    # Use double precision to avoid spuriously small trajectory changes near saturation.
    saved = np.empty((len(GRID),reps,len(test.x),k))
    rows = []
    pooled = []
    for r in range(reps):
        x,y,seed = draw(series,k,world,n,r)
        path,stop = one_path(x,y,test.x,k,mode,seed,switch)
        if not np.isfinite(path).all() or (k>1 and abs(path.sum(-1)).max()>1e-10):
            raise ArithmeticError(key,r)
        saved[:,r] = path[GRID,n:]
        w = weight(y,k)
        early = geometry(path,n,1,switch)
        late = geometry(path,n,switch,STEPS)
        count = np.bincount(y,minlength=k) if k>1 else np.array([n])
        row = dict(r=r,stop=stop,weight=w,min_count=count.min(),missing=int(count.min()==0),
                   **{"pre_"+name:v for name,v in early.items()},**late)
        if k==1:
            row["amplitude"] *= np.sqrt(w)
            row["pre_amplitude"] *= np.sqrt(w)
        risk = conditional(saved[:,r],test)
        train = empirical(path[GRID,:n],y)
        row["train"] = w*train[-1].mean()
        row["train33"] = w*train[GRID==33].mean()
        row["at_switch"] = w*risk[GRID==switch].mean()
        row["at_zero"] = w*risk[0].mean()
        for t in (1,17,33,49,65):
            row[f"risk{t}"] = w*risk[GRID==t].mean()
        row["raw"] = risk[-1].mean()
        row["risk"] = row["risk65"]
        row["wrong"] = (np.diff(risk[GRID>=switch],axis=0)>1e-12).mean()
        if "rare" in test.groups:
            row["rare_risk"] = w*risk[-1,test.groups["rare"]].mean()
        late_curve = path[switch::(STEPS-switch)//16,n:]
        if r%2==0:
            previous = late_curve.copy()
            previous_y = y
        else:
            scale = np.std(np.r_[y,previous_y], ddof=1) if k==1 else 1.
            d,end = pair_shape(late_curve,previous,1./scale)
            rows[-1].update(D=d,end=end)
            row.update(D=d,end=end)
        rows.append(row)
        pooled.append((risk.mean(1),train.mean(1)))
    data = pd.DataFrame(rows)
    w = data.weight.to_numpy()
    raw, train = np.array(pooled).transpose(1,2,0)
    curves, groups = [],[]
    for idx,t in enumerate(GRID):
        scores = saved[idx]
        b,v = decompose(scores,test,w,raw[idx])
        raw_b,raw_v = decompose(scores,test,np.ones_like(w),raw[idx]) if k==1 else (b,v)
        if t in (1,17,33,49,65):
            data[f"B{t}"] = b
            data[f"V{t}"] = v
        curves.append(dict(**meta,t=t,risk=(raw[idx]*w).mean(),train=(train[idx]*w).mean(),
                           floor=test.floor.mean()*w.mean(),B=b.mean(),V=v.mean(),raw=raw[idx].mean(),
                           raw_B=raw_b.mean(),raw_V=raw_v.mean(),raw_floor=test.floor.mean()))
        if t in (1,33,65):
            for item in local_profile(scores,test,w):
                groups.append(dict(**meta,t=t,**item))
    for key,col in reversed(list(meta.items())):
        data.insert(0,key,col)
    return data,pd.DataFrame(curves),pd.DataFrame(groups)


def fingerprint():
    names = [HERE/name for name in ("laws.py","measure.py","run.py","design.md",
                                    "timing-addendum.md","pilot.csv","pilot.py")]
    names.append(HERE.parents[1]/"src"/"boostpaths"/"phase_model.py")
    return {p.name:hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in names}


def job(arg):
    key,root = arg
    out = root/("_".join(map(str,key))+".pkl")
    if not out.exists():
        result = experiment(key)
        pd.to_pickle(result,out.with_suffix(".part"))
        out.with_suffix(".part").replace(out)
    return str(out)


def write_csv(frame,name):
    if name.endswith(".gz"):
        frame.to_csv(HERE/name, index=False, float_format="%.11g",lineterminator="\n",
                     compression=dict(method="gzip",mtime=0,compresslevel=5))
    else:
        frame.to_csv(HERE/name,index=False, float_format="%.11g",lineterminator="\n")


def execute(series,workers,refresh):
    start = time.perf_counter()
    keys = list(designs(series))
    files = fingerprint()
    info = dict(files=files,numpy=np.__version__,sklearn=sklearn.__version__,
                pandas=pd.__version__,series=series)
    tag = hashlib.sha256(json.dumps(info).encode()).hexdigest()[:16]
    root = CACHE/tag
    if refresh:
        root = root/str(time.time_ns())
    root.mkdir(exist_ok=True,parents=True)
    by_key = {}
    print("start",series,tag,len(keys),sum(t[-1] for t in keys),"histories",flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(job,(key,root)):key for key in keys}
        for i,future in enumerate(as_completed(pending),1):
            by_key[pending[future]] = future.result()
            if i%10==0 or i==len(keys):
                print(series,i,len(keys),round(time.perf_counter()-start,1),flush=True)
    if fingerprint()!=files:
        raise RuntimeError("Calculation inputs changed during execution")
    # Only pickle files generated by this local run directory are used for resumption.
    results = [pd.read_pickle(by_key[key]) for key in keys]
    for group,frames in zip(("draws.csv.gz","curves.csv","local.csv"),zip(*results),strict=True):
        write_csv(pd.concat(frames,ignore_index=True),series+"_"+group)
    info.update(arms=len(keys),histories=sum(t[-1] for t in keys))
    (HERE/f"{series}_inputs.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series",nargs="+",choices=("main","sizes","timing","stress"))
    parser.add_argument("--workers",type=int,default=min(8,os.cpu_count() or 1))
    parser.add_argument("--refresh",action="store_true",help="Ignore local calculation cache")
    args = parser.parse_args()
    for series in args.series:
        execute(series,args.workers,args.refresh)
