"""Execute the fixed local-phase study. See protocol.md. Only small diagnostics are archived."""
import argparse
import hashlib
import itertools
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from assessment import (HERE, SERIES, WORLDS, EXTRA, TASKS, GRID, draw, panel,
                        conditional, weight, timing, rank_corr, save)
from boostpaths.local_phase import LocalPhaseBoost, MODES
from measure import geometry, decompose, pair_shape
from laws import empirical

CACHE = HERE.parents[1]/"outputs"/"local_phase"
GROUP = 4
HARD = {"hard","cv"}


def designs(series):
    sizes = [64,256,512] if series=="sizes" else [128]
    worlds = {"main":WORLDS,"stress":EXTRA,"sizes":("additive","contrast")}[series]
    reps = 128 if series=="main" else 32
    for k,w,n in itertools.product((8,3,2,1),worlds,sizes):
        yield (series,k,w,n,reps)


def fingerprint():
    names = [HERE/name for name in ("run.py","assessment.py","protocol.md")]
    names += [HERE.parent/"two_phase"/x for x in ("laws.py","measure.py")]
    names += [HERE.parents[1]/"src"/"boostpaths"/x for x in ("local_phase.py","phase_model.py")]
    return {f.name:hashlib.sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in names}


def fit_one(key,te,r):
    series,k,world,n,reps = key
    x,y,seed = draw(series,k,world,r,n)
    model = LocalPhaseBoost(k=k,seed=seed).fit(x,y)
    tr = model.paths()
    test = model.paths(te.x)
    curves = model.rule_.curve(test["plain"])
    scale = weight(y,k)
    tm,tau,opt,gain,regret = timing(test["plain"],curves,model.global_transition_,te,scale)
    tm.update(r=r,train_tau=model.train_transition_.mean(),
              absent=float(k>1 and len(np.unique(y))<k),
              train_tau_sd=model.train_transition_.std(),weight=scale)
    group = te.groups["rare"] if world=="rare" else te.groups["weak"]
    tm["subgroup"] = int(group.sum())
    if not group.all():
        tm.update(tau_gap=tau[group].mean()-tau[~group].mean(),
                  opt_gap=opt[group].mean()-opt[~group].mean())
    metrics,ends,late = {},[],[]
    for name in MODES:
        path = test[name]
        risk = conditional(path[-1],te)
        stats = dict(r=r,mode=name,risk=scale*risk.mean(),raw=risk.mean(),
                     train=scale*empirical(tr[name][-1],y).mean(),
                     risk33=scale*conditional(path[33],te).mean(),
                     subgroup=scale*risk[group].mean())
        if not group.all():
            stats["other"] = scale*risk[~group].mean()
        if name not in HARD:
            both = np.concatenate((tr[name],path),axis=1)
            pre = geometry(both,n,1,33)
            post = geometry(both,n,33,65)
            stats.update(pre_H=pre["H"],pre_W=pre["W"],**post)
            if k==1:
                stats["amplitude"] *= np.sqrt(scale)
        metrics[name] = stats
        ends.append(path[-1])
        late.append(path[33::2])
    for name in ("hard","post","post_global","cv"):
        if abs(tm[name]-metrics[name]["risk"])>1e-10:
            raise ArithmeticError((key,r,name))
    if np.max(np.abs(tr["local"][0]-tr["global"][0]))>1e-12:
        raise ArithmeticError("start mismatch")
    # Per-test-object diagnostics for the first history and retraining stability.
    detail = np.stack((tau,opt,gain,regret,conditional(test["local"][-1],te)*scale,
                       conditional(test["global"][-1],te)*scale,group,
                       curves[:,9]-curves[:,-1],curves[:,9]-curves[:,10]))
    return tm,metrics,np.array(ends),np.array(late),detail,y


def block(job):
    key,idx,root = job
    series,k,world,n,reps = key
    dest = root/f"{k}_{world}_{n}_{idx}.npz"
    if dest.exists():
        return dest
    te = panel(series,k,world)
    time_data,method_data,ends,examples = [],[],[],[]
    for r in range(idx*GROUP,(idx+1)*GROUP):
        tm,met,last,phase,d,y = fit_one(key,te,r)
        ends.append(last)
        examples.append(d)
        if r%2==0:
            previous_y,previous_phase,tau = y,phase,d[0]
        else:
            scale = np.std(np.r_[y,previous_y],ddof=1) if k==1 else 1.
            for j,name in enumerate(MODES):
                distance,end = pair_shape(phase[j],previous_phase[j],1./scale)
                pair_stats = dict(end=end)
                if name not in HARD:
                    pair_stats["D"] = distance
                met[name].update(pair_stats)
                method_data[-1][name].update(pair_stats)
            # Exact expected distance and agreement under random reallocation.
            binsA = np.bincount(np.searchsorted(GRID,tau),minlength=len(GRID))/len(tau)
            binsB = np.bincount(np.searchsorted(GRID,d[0]),minlength=len(GRID))/len(tau)
            expected = binsA@abs(GRID[:,None]-GRID[None,:])@binsB
            a,b = tau>33,d[0]>33
            pair = dict(tau_diff=np.mean(abs(tau-d[0])),tau_random=expected,
                        agree33=np.mean(a==b),random33=a.mean()*b.mean()+(1-a.mean())*(1-b.mean()),
                        tau_corr=rank_corr(tau,d[0]))
            tm.update(pair)
            time_data[-1].update(pair)
        method_data.append(met)
        time_data.append(tm)
    with dest.with_suffix(".tmp").open("wb") as file:
        np.savez(file,ends=ends,details=examples,
                 timing=pd.DataFrame(time_data).to_json(orient="records",double_precision=15),
                 methods=pd.DataFrame([m for d in method_data for m in d.values()]).to_json(
                     orient="records",double_precision=15))
    dest.with_suffix(".tmp").replace(dest)
    return dest


def reduce_blocks(key,paths):
    series,k,world,n,reps = key
    te = panel(series,k,world)
    tm,rows,ends,details = [],[],[],[]
    for file in paths:
        with np.load(file,allow_pickle=False) as data:
            tm.extend(json.loads(data["timing"].item()))
            rows.extend(json.loads(data["methods"].item()))
            ends.append(data["ends"])
            details.append(data["details"])
    t = pd.DataFrame(tm)
    frame = pd.DataFrame(rows)
    assert np.array_equal(t.r,np.arange(reps))
    z = np.concatenate(ends)
    scale = t.weight.to_numpy()
    for j,name in enumerate(MODES):
        mask = frame["mode"]==name
        sub = frame[mask]
        assert np.array_equal(sub.r,np.arange(reps))
        raw = sub.raw.to_numpy()
        b,v = decompose(z[:,j],te,scale,raw)
        frame.loc[mask,"B"] = b
        frame.loc[mask,"V"] = v
        frame.loc[mask,"floor"] = scale*te.floor.mean()
        np.testing.assert_allclose(sub.risk,scale*te.floor.mean()+b+v,rtol=0.,atol=1.e-10)
    detail = np.concatenate(details)
    columns = ["tau","oracle_tau","benefit","regret","local_risk","global_risk","weak_or_rare",
               "estimate_tail","estimate_next"]
    example = pd.DataFrame(detail[0].T,columns=columns)
    example["row"] = np.arange(len(te.x))
    for j in (0,1,2,3,4,5):
        example["avg_"+columns[j]] = detail[:,j].mean(0)
    example["tau_sd_over_train"] = detail[:,0].std(axis=0)
    example["p_continue"] = (detail[:,0]>33).mean(axis=0)
    for result in (t,frame,example):
        for col,value in reversed([("series",series),("k",k),("world",world),("n",n)]):
            result.insert(0,col,value)
    return t,frame,example


def execute(series,workers,refresh):
    start = time.perf_counter()
    keys = list(designs(series))
    files = fingerprint()
    info = dict(files=files,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,
                python=platform.python_version(),sklearn=sklearn.__version__,
                series=series,seed=SERIES[series],R=sum(key[-1] for key in keys))
    tag = hashlib.sha256(json.dumps(info).encode()).hexdigest()[:16]
    root = CACHE/tag
    if refresh:
        root = root/str(time.time_ns())
    root.mkdir(exist_ok=True,parents=True)
    jobs = [(key,b,root) for key in keys for b in range(key[-1]//GROUP)]
    print("start",series,tag,info["R"],"fits",flush=True)
    collected = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        output = iter(pool.map(block,jobs))
        for key in keys:
            paths = [next(output) for _ in range(key[-1]//GROUP)]
            collected.append(reduce_blocks(key,paths))
            print(series,*key[1:4],round(time.perf_counter()-start,1),flush=True)
    if files!=fingerprint():
        raise ValueError("Inputs changed")
    for group,frames in zip(("timing","methods","objects"),zip(*collected),strict=True):
        save(pd.concat(frames,ignore_index=True),f"{series}_{group}.csv.gz")
    (HERE/f"{series}_inputs.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series",nargs="+",choices=("main","sizes","stress"))
    parser.add_argument("--workers",type=int,default=min(8,os.cpu_count() or 1))
    parser.add_argument("--refresh",action="store_true")
    args = parser.parse_args()
    for series in args.series:
        execute(series,args.workers,args.refresh)
