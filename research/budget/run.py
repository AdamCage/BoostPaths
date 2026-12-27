"""Run the frozen grid. Every learner gets only training labels, including flat."""
from panel import ROOT, HERE, jobs, digest, fold_hash, index_hash
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
import argparse
import json
import platform
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from boostpaths.search import SearchBoost
import real_data
import sim_data


def signature():
    files = [HERE/f for f in ("design.md","panel.py","run.py")]
    files += [HERE.parent/"direction"/f for f in ("real_data.py","sim_data.py")]
    files += [ROOT/"src/boostpaths"/(f+".py") for f in ("search","search_kernel","direction",
              "direction_kernel","direction_calibration","symmetric","symmetric_kernel","label_budget")]
    files += [ROOT/"env/regularization/uv.lock",ROOT/"experiments/054.json"]
    packages = ("numpy","scipy","pandas","scikit-learn","catboost","numba")
    return dict(python=platform.python_version(),versions={p:version(p) for p in packages},
                sha256_lf={f.relative_to(ROOT).as_posix():digest(f) for f in files})


def grid(series):
    configs = {}
    for prefix,policy in (("F","profile"), ("A","adaptive")):
        for mods in ("","B","C","BC"):
            if series=="budget" or prefix=="A" or not mods:
                configs[prefix+mods]=dict(policy=policy,center="B" in mods,geometry="C" in mods)
    configs["flat"]=dict(policy="flat")
    if series=="budget":
        for k in (2,3,6,12,16):
            configs["K"+str(k)] = dict(policy=k)
        configs.update(half=dict(scale=.125),double=dict(scale=.5))
    return configs


def all_jobs(series):
    if series=="budget":
        yield from jobs()
    elif series=="sizes":
        yield from (j for j in real_data.jobs() if j[0]=="sizes")
    else:
        for name in sim_data.WORLDS:
            for r in range(32):
                for p in (12,128):
                    yield "sim",name,r,128,p


def unpack(job):
    series,name,r,B = job[:4]
    if series=="sim":
        p = job[4]
        x,y,xt,target,group,folds,seed=sim_data.draw(name,r,B,p)
        train_hash=test_hash=""
    else:
        x,y,tr,te,folds,seed=job[4:]
        assert len(tr)==B and len(te)>0 and not len(np.intersect1d(tr,te))
        train_hash,test_hash=index_hash(tr),index_hash(te)
        x,y,xt,target,group=x[tr],y[tr],x[te],y[te],None
        p=x.shape[1]
    info=dict(series=series,task=name,repeat=r,B=B,p=p,seed=seed,
              n_positive=int(y.sum()),fallback=int(not folds),n_eval=len(xt),
              train_hash=train_hash,test_hash=test_hash,fold_hash=fold_hash(folds))
    return info,x,y,xt,target.astype(float),folds,group


def fit_predict(x,y,xt,folds,seed,config):
    start=perf_counter()
    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter("always")
        model=SearchBoost(seed=seed,**config).fit(x,y,folds=folds)
        assert all("Refining affine" in str(e.message) for e in events)
    raw=model.raw_margin(xt)
    a,b=model.coef_
    calibrated=a*raw+b
    elapsed=perf_counter()-start
    assert np.isfinite(calibrated).all() and model.fallback_==(not folds)
    for path in model.paths_:
        assert np.isfinite(path.stats).all() and np.diff(path.stats[:,2]).max()<=1.e-11
    k=model.attempts_
    def used(v):
        return v[v>0].mean() if np.any(v) else 0.
    extra=dict(depth=model.depth_,slope=a,intercept=b,seconds=elapsed,refines=len(events),
               trials=int(k.sum()),inner=model.inner_trials_,reached=np.count_nonzero(k),
               mean_k=used(k),root=used(k[:,:,0]),deep=used(k[:,:,-1]),
               early=used(k[:,:128]),late=used(k[:,-128:]),
               minimum=int((k==2).sum()),maximum=int((k==16).sum()),
               backtracks=int(sum(path.stats[:,3].sum() for path in model.paths_)))
    return extra,raw,calibrated


def one(job):
    info,x,y,xt,target,folds,group=unpack(job)
    rows=[]
    with threadpool_limits(limits=1):
        for name,config in grid(job[0]).items():
            stats,raw,z=fit_predict(x,y,xt,folds,info["seed"],config)
            ll=np.logaddexp(0.,z)-target*z
            row=dict(**info,model=name,**stats,logloss=ll.mean(),
                     raw=np.mean(np.logaddexp(0.,raw)-target*raw),
                     brier=np.mean((expit(z)-target)**2+target*(1-target)))
            if group is None:
                row["auc"]=roc_auc_score(target,z) if np.ptp(target)>0 else np.nan
            else:
                row["group"]=ll[group].mean()
            rows.append(row)
    return rows


KEY=["series","task","repeat","B","p","model"]


def run(series,workers):
    path=HERE/(series+"_runs.csv")
    meta=HERE/(series+"_inputs.json")
    spec=signature()
    items=list(all_jobs(series))
    assert len(items)==dict(budget=168,sizes=352,sim=512)[series]
    records={}
    if path.exists():
        assert json.loads(meta.read_text())==spec
        prev=pd.read_csv(path,float_precision="round_trip",keep_default_na=False)
        for k,f in prev.groupby(KEY[:-1]):
            assert sorted(f.model)==sorted(grid(series))
            records[k]=f.to_dict("records")
    else:
        meta.write_text(json.dumps(spec,indent=2)+"\n")
    todo={}
    for job in items:
        key=job[:4]+(job[4] if series=="sim" else job[4].shape[1],)
        if key not in records:
            todo[key]=job
    assert len(todo)+len(records)==len(items)
    begin=perf_counter()
    print(series,len(todo),"pending",flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures={pool.submit(one,job):k for k,job in todo.items()}
        for f in as_completed(futures):
            records[futures[f]]=f.result()
            if len(records)%32==0 or len(records)==len(items) or len(records)==1:
                table=pd.DataFrame([row for key in sorted(records) for row in records[key]])
                tmp=path.with_suffix(".tmp")
                table.to_csv(tmp,index=False,lineterminator="\n")
                tmp.replace(path)
                print(series,len(records),"/",len(items),round(perf_counter()-begin,1),"s",flush=True)
    assert signature()==spec


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--workers",type=int,default=5)
    arg.add_argument("--series",choices=["budget","sizes","sim"],nargs="+",default=["budget","sizes","sim"])
    args=arg.parse_args()
    for series in args.series:
        run(series,args.workers)
