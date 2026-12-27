"""Two standard CatBoost fits per fold, equal-weight margins, one OOF calibrator."""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import time
import warnings

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OLD = HERE.parent/"direction"
sys.path[:0] = [str(REPO/"src"), str(OLD)]

import catboost
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from threadpoolctl import threadpool_limits

import real_cat
from boostpaths.direction import calibration_params
from real_data import b, jobs

META = HERE/"bag_meta.json"
OUT = HERE/"bag_runs.csv"
TEMP = HERE/"bag_partial.csv"
TAGS = ("std","second","bag")
KEY = ["task","repeat"]


def inputs():
    files = [HERE/"bag.py", HERE/"bag_design.md", OLD/"real_data.py", OLD/"real_cat.py",
             OLD/"real_cat_runs.csv", REPO/"experiments/054.json", Path(b.__file__)]
    files += [REPO/"src/boostpaths"/(name+".py") for name in ("direction","direction_calibration")]
    return dict(python=platform.python_version(),catboost=catboost.__version__,
                numpy=np.__version__,sklearn=sklearn.__version__,
                scipy=scipy.__version__,pandas=pd.__version__,
                sha256_lf={f.relative_to(REPO).as_posix():
                           sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                           for f in files})


def base_jobs():
    for job in jobs():
        if job[0] != "base":
            break
        yield job


def calc(x,y,xt,folds,seed):
    """No Test targets are in scope. All three calibrations have their own OOF logits."""
    oof = np.full((2,len(y)),np.nan)
    test = np.full((2,len(xt)),np.nan)
    start = time.perf_counter()
    for j,s in enumerate(seed):
        for k,(a,v) in enumerate(folds):
            oof[j,v] = real_cat.fit_score(x[a], y[a], x[v], s+8192*k)
        test[j] = real_cat.fit_score(x,y,xt,s+3*8192)
    assert np.isfinite(oof).all() and np.isfinite(test).all()
    predictions, log = {}, {}
    for i,tag in enumerate(TAGS):
        z,v = (oof[i],test[i]) if i<2 else (oof.mean(0),test.mean(0))
        with warnings.catch_warnings(record=True) as events:
            warnings.simplefilter("always")
            a,b0 = calibration_params(z,y)
        assert all("Refining affine" in str(ev.message) for ev in events)
        err = expit(a*z+b0)-y
        da = err@z+8*(a-1.)
        kkt = max(abs(err.sum()+8*b0), abs(da) if a>0 else max(0.,-da))
        assert a>=0 and np.isfinite(kkt)
        log.update({"slope_"+tag:a,"intercept_"+tag:b0,"kkt_"+tag:kkt,
                    "refined_"+tag:len(events)})
        predictions[tag+"_full"] = v
        predictions[tag+"_cal"] = a*v+b0
    log["seconds"] = time.perf_counter()-start
    return predictions,log


def one(job):
    series,task,r,B,x,y,tr,te,folds,seed = job
    assert series=="base" and B==128 and folds
    info = real_cat.metadata(job)
    i = b.NAMES.index(task)
    s = [b.model_seed(i,r,d,0) for d in (0,1)]
    assert seed==s[0] and s[1]!=seed
    with threadpool_limits(1):
        p,log = calc(x[tr],y[tr],x[te],folds,s)
        info.update(log,second_seed=s[1])
        for tag,z in p.items():
            info.update(real_cat.metrics(y[te],z,tag))
    assert info["bag_full"] <= .5*(info["std_full"]+info["second_full"])+1.e-12
    return info


def save(rows):
    frame = pd.DataFrame(rows).sort_values(KEY)
    tmp = TEMP.with_suffix(".tmp")
    frame.to_csv(tmp,index=False,lineterminator="\n")
    tmp.replace(TEMP)


def run(workers,resume):
    assert __debug__ and catboost.__version__=="1.2.10"
    meta = inputs()
    if resume:
        assert json.loads(META.read_text()) == meta
        rows = pd.read_csv(TEMP,float_precision="round_trip").to_dict("records")
    else:
        META.write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
        rows = []
    done = {(r["task"],r["repeat"]) for r in rows}
    jobs = list(base_jobs())
    assert len(done)==len(rows) and len(jobs)==336 and done<={j[1:3] for j in jobs}
    pending = [j for j in jobs if j[1:3] not in done]
    # Interleave tasks for load balancing. Fix the submission order.
    np.random.default_rng(625113).shuffle(pending)
    start = time.perf_counter()
    print("Pending",len(pending),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(one,job) for job in pending]
        try:
            for f in as_completed(futures):
                rows.append(f.result())
                if len(rows)%6==0:
                    save(rows)
                    print(len(rows),round(time.perf_counter()-start,1),flush=True)
        finally:
            if rows:
                save(rows)
    assert len(rows)==336 and inputs()==meta
    TEMP.replace(OUT)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,choices=range(1,7),default=6)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    run(args.jobs,args.resume)
