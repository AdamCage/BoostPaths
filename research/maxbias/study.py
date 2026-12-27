"""Frozen comparison engine for 061. Run at repository root."""
import os
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT/"src")]
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

import novel


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def read(path):
    return pd.read_csv(path,keep_default_na=False,na_values=[""])


def inputs(batch):
    from competitors import versions
    paths=[HERE/f for f in ("plan.md","study.py","competitors.py","novel.py","novel_sources.json")]
    paths.extend(ROOT/"src/boostpaths"/(name+".py") for name in
                 ("direction","direction_calibration","direction_kernel","symmetric",
                  "symmetric_kernel","search","search_kernel","maxbias","maxbias_kernel",
                  "development_registry","label_budget"))
    paths.extend([ROOT/"research/development-registry.csv",ROOT/"env/regularization/uv.lock"])
    if batch=="development":
        paths.extend(HERE.parent/"budget"/f for f in ("panel.py","budget_runs.csv","cat.csv","extra.csv"))
    return dict(python=platform.python_version(),packages={p:version(p) for p in
          ("numpy","scipy","pandas","numba")},competitors=versions(),batch=batch,
          sha256_lf={f.relative_to(ROOT).as_posix():digest(f) for f in paths})


def jobs(batch):
    if batch=="development":
        sys.path.insert(1,str(HERE.parent/"budget"))
        from panel import jobs as old_jobs
        for _,name,r,n,x,y,tr,te,folds,seed in old_jobs():
            yield "dev",name,r,n,x,y,tr,te,folds,seed
        return
    for i,(name,x,y) in enumerate(novel.panels()):
        for r in range(6):
            order=np.random.default_rng([610710,i,r]).permutation(len(y))
            for n in (64,128):
                tr,te=order[:n],order[128:]
                folds=[]
                if np.bincount(y[tr],minlength=2).min()>=3:
                    folds=list(StratifiedKFold(3,shuffle=True,random_state=61071000+6*i+r)
                               .split(x[tr],y[tr]))
                yield "new",name,r,n,x,y,tr,te,folds,1610000000+32768*(6*i+r)


def metadata(job):
    panel,name,r,n,x,y,tr,te,folds,seed=job
    def h(indices):
        return sha256(np.asarray(indices,dtype="<i8").tobytes()).hexdigest()
    assert len(tr)==n and len(te)>0 and not len(np.intersect1d(tr,te))
    if folds:
        assert len(folds)==3
        np.testing.assert_array_equal(np.sort(np.concatenate([v for _,v in folds])),np.arange(n))
        for a,v in folds:
            np.testing.assert_array_equal(np.sort(np.r_[a,v]),np.arange(n))
    else:
        assert np.bincount(y[tr],minlength=2).min()<3
    return dict(panel=panel,task=name,repeat=r,B=n,p=x.shape[1],seed=seed,
                train_hash=h(tr),test_hash=h(te),
                fold_hash=h([j for pair in folds for a in pair for j in (len(a),*a)]),
                positives=int(y[tr].sum()),test_count=len(te),fallback=int(not folds))


def ours(x,y,xt,folds,seed):
    from boostpaths.maxbias import MaxBiasBoost
    from boostpaths.search import SearchBoost
    results={}
    for key,mode in (("FB","fb"),("Max","max"),("Gate","gate"),("Shuffle","shuffle"),
                     ("FB3","fb"),("Max3","max")):
        core=key[:-1] if key.endswith("3") else None
        if core and results[core][2]["binary_any"]==0:
            z,v,base=results[core]
            results[key]=(z,v,dict(base,shared=1,seconds=0.))
            continue
        t0=perf_counter()
        if key=="FB":
            obj=SearchBoost(policy="profile",center=True,seed=seed)
        else:
            obj=MaxBiasBoost(mode=mode,seed=seed,fixed3=core is not None)
        obj.fit(x,y,folds=folds)
        z=obj.raw_margin(xt)
        a,b=obj.coef_
        cal=a*z+b
        seconds=perf_counter()-t0
        binary_any=int(any(all(np.unique(col).size<=2 for col in u.T) for u in
                           [x]+[x[tr] for tr,_ in folds]))
        stats=dict(shared=0,seconds=seconds,depth=obj.depth_,binary_any=binary_any,
                   trials=int(obj.attempts_.sum()),inner=int(obj.inner_trials_),
                   slope=a,intercept=b,backs=int(sum(p.stats[:,3].sum() for p in obj.paths_)))
        assert obj.fallback_==(not folds)
        for path in obj.paths_:
            assert np.isfinite(path.stats).all() and np.diff(path.stats[:,2]).max()<1.e-11
        if mode!="fb" and not obj.fallback_:
            trace=obj.trace_
            valid=trace[:,:,:,3]>0
            active=trace[valid]
            assert np.isfinite(trace).all() and (active[:,1]>=0).all()
            assert np.all((active[:,2]>=0)&(active[:,2]<=1))
            if len(active):
                stats.update(levels=len(active),alpha=active[:,2].mean(),
                             zero=(active[:,2]==0.).mean(),positive=(active[:,0]>1.e-12).mean())
                if mode=="max":
                    stats.update(maximum=active[:,0].mean(),bias=active[:,1].mean(),
                                 residual=(active[:,0]-active[:,1]).mean(),mcse=active[:,4].mean())
        results[key]=(z,cal,stats)
    return results


def metrics(y,z):
    assert z.shape==y.shape and np.isfinite(z).all()
    return dict(loss=np.mean(np.logaddexp(0.,z)-y*z),brier=np.mean((expit(z)-y)**2),
                auc=roc_auc_score(y,z) if np.ptp(y)>0 else np.nan)


def one(job,batch):
    _,_,_,_,x,y,tr,te,folds,seed=job
    meta=metadata(job)
    with threadpool_limits(limits=1):
        xt=x[te]
        if batch=="competitors":
            from competitors import predict
            start=perf_counter()
            result=predict(x[tr],y[tr],xt,folds,seed)
            total=perf_counter()-start
            predictions={k:(u,v,dict(choice=c,group_seconds=total)) for k,(u,v,c) in result.items()}
        else:
            predictions=ours(x[tr],y[tr],xt,folds,seed)
    return [dict(**meta,model=key,**extra,**metrics(y[te],v),
                 **{"raw_"+k:val for k,val in metrics(y[te],u).items()})
            for key,(u,v,extra) in predictions.items()]


KEY=["panel","task","repeat","B"]
OWN={"FB","FB3","Max","Max3","Gate","Shuffle"}
OTHER={"Cat","CatCV","LGB","ET"}


def run(batch,workers):
    path=HERE/(batch+".csv")
    meta=HERE/(batch+"_inputs.json")
    spec=inputs(batch)
    pairs={j[:4]:j for j in jobs(batch)}
    assert len(pairs)==(168 if batch=="development" else 144)
    records={}
    if path.exists():
        assert json.loads(meta.read_text())==spec
        for key,df in read(path).groupby(KEY):
            assert key in pairs and not df.model.duplicated().any()
            assert set(df.model)==(OTHER if batch=="competitors" else OWN)
            assert all((df[k]==v).all() for k,v in metadata(pairs[key]).items())
            records[key]=df.to_dict("records")
    else:
        meta.write_text(json.dumps(spec,indent=2)+"\n",encoding="utf-8",newline="\n")
    start=perf_counter()
    pending=[v for k,v in pairs.items() if k not in records]
    # Run larger tasks first, without changing output order or seeds.
    pending.sort(key=lambda j:-(j[4].shape[1]*j[3]))
    print(batch,len(pending),"pending",flush=True)
    with ProcessPoolExecutor(workers) as pool:
        future={pool.submit(one,j,batch):j[:4] for j in pending}
        for f in as_completed(future):
            records[future[f]]=f.result()
            if len(records)%8==0 or len(records)==len(pairs) or len(records)==1:
                out=pd.DataFrame([row for key in pairs if key in records for row in records[key]])
                tmp=path.with_suffix(".tmp")
                out.to_csv(tmp,index=False,lineterminator="\n")
                tmp.replace(path)
                print(batch,len(records),"/",len(pairs),round(perf_counter()-start,1),"s",flush=True)
    assert set(records)==set(pairs) and spec==inputs(batch)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("batch",choices=("competitors","new","development"))
    arg.add_argument("--workers",type=int,default=5)
    opts=arg.parse_args()
    run(opts.batch,opts.workers)
