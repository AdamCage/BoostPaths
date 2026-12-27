"""Calibrated CatBoost on 4 fresh permutations of each known 054 task."""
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
from time import perf_counter
import warnings

import catboost
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from threadpoolctl import threadpool_limits

from boostpaths.direction import calibration_params
from boostpaths.direction_calibration import refine
from fresh_data import jobs, index_hash

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/"direction"))
from real_cat import fit_score, metrics, metadata

KEYS = ["series", "task", "repeat", "B"]
COLUMNS = list(pd.read_csv(HERE.parent/"direction/real_cat_runs.csv", nrows=0).columns)
CHECKS = ["fold_hash", "refined", "coef_error", "kkt"]
PART = HERE/"fresh_cat_partial.csv"
OUT = HERE/"fresh_cat_runs.csv"
AUDIT = HERE/"fresh_cat_checks.csv"
META = HERE/"fresh_cat_meta.json"


def sources():
    files = [HERE/name for name in ("fresh_cat.py", "fresh_data.py", "fresh_design.md")]
    files += [HERE.parent/"direction"/name for name in ("real_cat.py", "real_data.py")]
    files += [ROOT/"src/boostpaths"/name for name in (
        "label_budget.py", "direction.py", "direction_calibration.py")]
    files += [ROOT/"experiments/054.json", ROOT/"env/regularization/uv.lock"]
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                catboost=catboost.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                sha256_lf={f.relative_to(ROOT).as_posix():
                           sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in files})


def fold_hash(folds):
    v = [k for a, b in folds for s in (a, b) for k in (len(s), *s)]
    return index_hash(v)


def calibrate(z, y):
    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter("always")
        a, b = calibration_params(z, y)
    assert len(events)<=1 and all("Refining affine" in str(e.message) for e in events)
    alt = refine(z, y)
    discrepancy = np.max(abs(alt-[a,b]))
    e = expit(a*z+b)-y
    g = e @ z + 8*(a-1.)
    kkt = max(abs(e.sum()+8*b), abs(g) if a>0 else max(0.,-g))
    assert a>=0. and discrepancy<1.e-6 and kkt<1.e-4
    return a, b, int(bool(events)), discrepancy, kkt


def one(job):
    _, _, _, B, x, y, tr, te, folds, seed = job
    info = metadata(job)
    xt, yt = x[te], y[te]
    x, y = x[tr], y[tr]
    with threadpool_limits(limits=1):
        t0 = perf_counter()
        if not folds:
            p = (y.sum()+.5)/(B+1.)
            z = np.full(len(xt), np.log(p/(1-p)))
            t1 = perf_counter()
            a, b, refined, err, kkt = 1., 0., 0, np.nan, np.nan
        else:
            z = fit_score(x, y, xt, seed+3*8192)
            t1 = perf_counter()
            oof = np.full(B, np.nan)
            for k, (i, j) in enumerate(folds):
                oof[j] = fit_score(x[i], y[i], x[j], seed+k*8192)
            assert np.isfinite(oof).all()
            a, b, refined, err, kkt = calibrate(oof, y)
        calibrated = a*z+b
        t2 = perf_counter()
        return dict(**info, **metrics(yt, z, "std_full"), **metrics(yt, calibrated, "std_cal"),
                    slope=a, intercept=b, seconds_full=t1-t0, seconds_cal=t2-t0,
                    source="constant" if not folds else "refit",fold_hash=fold_hash(folds),
                    refined=refined,coef_error=err,kkt=kkt)


def key(row):
    return tuple(row[k] for k in KEYS)


def write(frame, dest):
    tmp = dest.with_suffix(".tmp")
    frame.to_csv(tmp,index=False,lineterminator="\n")
    tmp.replace(dest)


def fit(workers, resume):
    assert catboost.__version__=="1.2.10"
    items = list(jobs())
    spec = sources()
    if resume:
        assert json.loads(META.read_text()) == spec
        restored = pd.read_csv(PART, float_precision="round_trip")
        got = {key(row):row for row in restored.to_dict("records")}
        assert len(restored)==len(got)
    else:
        META.write_text(json.dumps(spec,indent=2)+"\n", encoding="utf-8")
        got = {}
    assert len(items)==168 and set(got)<={job[:4] for job in items}
    for job in items:
        if job[:4] in got:
            old=got[job[:4]]
            assert all(old[k]==v for k,v in metadata(job).items())
            assert old["fold_hash"]==fold_hash(job[-2])
    def frame():
        return pd.DataFrame([got[j[:4]] for j in items if j[:4] in got],columns=COLUMNS+CHECKS)
    t0=perf_counter()
    pending=[j for j in items if j[:4] not in got]
    print("Remaining",len(pending),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures={pool.submit(one,job):job[:4] for job in pending}
        for f in as_completed(futures):
            row=f.result()
            assert set(row)==set(COLUMNS+CHECKS) and key(row)==futures[f]
            got[key(row)]=row
            write(frame(),PART)
            if len(got)%8==0 or len(got)==1:
                print(len(got),"/ 168",round(perf_counter()-t0,1),"s",flush=True)
    assert sources()==spec and len(got)==168
    result=frame()
    assert not result.duplicated(KEYS).any()
    write(result[KEYS+CHECKS], AUDIT)
    write(result[COLUMNS], OUT)
    if PART.exists():
        PART.unlink()
    print("Complete",len(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,choices=range(1,6),default=5)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--refit",action="store_true")
    mode.add_argument("--resume",action="store_true")
    options=parser.parse_args()
    fit(options.jobs,options.resume)
