"""Run timed parity checks and a technical pilot without reading any query or scoring test."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS",
            "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"

import time
START=time.perf_counter(),time.process_time()

import json
import sys
import traceback
import ctypes
from concurrent.futures import ProcessPoolExecutor,as_completed

import numpy as np
from scipy.special import expit
from .adapters import BASIC,EARLY,MIXES,RIVALS,SINGLE,TABLE,Encoder,fit_one,fit_original,raw,native_data,split_valid
from .data import PLAN,OUT,read,sha,LOCAL
from .inventory import HERE,write


def memory():
    if os.name!="nt":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.
    class Counters(ctypes.Structure):
        _fields_=[("cb",ctypes.c_ulong),("faults",ctypes.c_ulong)]+[(s,ctypes.c_size_t)
            for s in ("peak","working","ppp","pp","pnp","np","page","peakpage")]
    pm=Counters()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(pm),ctypes.sizeof(pm)):
        raise OSError("Working set measurement failed")
    return pm.peak/2**20


def fixture():
    rng=np.random.default_rng(266)
    x=rng.normal(size=(312,7))
    x[:,1]=rng.integers(1,8,len(x))
    x[:,3]=rng.integers(1,31,len(x))
    x[::19,4]=np.nan
    x[-24:,1]=70
    y=(x[:,0]+.5*(x[:,1]>4)+rng.normal(size=len(x))>.5).astype(int)
    g=np.arange(len(y))//2
    def role(a,b):
        return dict(x=x[a:b],y=y[a:b],g=g[a:b])
    return dict(cats=[1,3],temporal=False,task="fixture",fold=0),role(0,200),role(200,288),x[288:]


def parity(name):
    meta,a,b,q=fixture()
    seed=PLAN["seed"]
    m=fit_one(name,meta,a,b,12,5,seed)
    # Independent materialization of the estimator call, including rank/median lookup.
    x=a["x"]
    native=name in RIVALS
    def convert(u):
        z=u.copy()
        for j in range(z.shape[1]):
            if j in meta["cats"]:
                levels,counts=np.unique(x[:,j],return_counts=True)
                vocab=dict(zip(levels[np.argsort(-counts,kind="stable")],range(1,len(levels)+1)))
                z[:,j]=[vocab.get(val,0) for val in u[:,j]]
            elif not native:
                z[np.isnan(z[:,j]),j]=np.nanmedian(x[:,j])
        return native_data(z,name,meta["cats"]) if native else z
    early,cal=split_valid(b,seed)
    if name in TABLE:
        early=np.ones_like(early)
    direct=fit_original(name,convert(x),a["y"],convert(b["x"][early]),b["y"][early],
                  meta["cats"],a["g"],b["g"][early],None,seed,12,5)
    tol=2e-6 if name=="xgboost" else 1e-9
    f=raw(name,direct,convert(q))
    np.testing.assert_allclose(m.predict(q),m.slope*f+m.intercept,rtol=0,atol=tol)
    if name!="constant":
        np.testing.assert_array_equal(direct.classes_,[0,1])
        if hasattr(direct,"predict_proba"):
            p=direct.predict_proba(convert(q))
            np.testing.assert_allclose(p[:,1],expit(f),atol=tol,rtol=0)
        for k in ("rounds_","weights_","n_estimators_","tree_count_","best_iteration_","validation_fold_"):
            if hasattr(direct,k):
                np.testing.assert_array_equal(getattr(direct,k),getattr(m.model,k))
    return float(np.max(np.abs(m.predict(q)-(m.slope*f+m.intercept))))


def run(name,profiles):
    from threadpoolctl import threadpool_limits
    out=[]
    rows=json.loads((OUT/"D.json").read_bytes())
    for task,rounds in [("fixture",12)]+profiles:
        start=time.perf_counter(),time.process_time()
        error=""
        gap=None
        try:
            with threadpool_limits(limits=1):
                if task=="fixture":
                    gap=parity(name)
                else:
                    meta=next(r for r in rows if r["task"]==task and not r["fold"])
                    train,val=read(meta,"train"),read(meta,"valid")
                    predictor=fit_one(name,meta,train,val,rounds,min(50,rounds//2),PLAN["seed"])
                    if not np.isfinite(predictor.predict(val["x"])).all():
                        raise ValueError("Non-finite")
        except Exception as exc:
            error=f"{type(exc).__name__} {exc}"
            traceback.print_exc()
        out.append(dict(method=name,task=task,rounds=rounds,status=error or "ok",gap=gap,
                        cpu=time.process_time()-start[1],wall=time.perf_counter()-start[0],
                        import_wall=start[0]-START[0] if not out else None,peak_mib=memory()))
        if error and task=="fixture":
            break
    return out


if __name__=="__main__":
    names=sys.argv[1:] or list(BASIC+EARLY+tuple(MIXES)+SINGLE+TABLE+RIVALS)
    profiles=[("banknote",96),("campaign",96),("heloc",96),("gas",96)]
    root=LOCAL/"pilot"
    root.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=min(10,len(names))) as pool:
        futures=[pool.submit(run,n,profiles) for n in names]
        for future in as_completed(futures):
            rows=future.result()
            name=rows[0]["method"]
            tmp=root/(name+".tmp")
            tmp.write_text(json.dumps(rows,indent=2),encoding="utf-8")
            tmp.replace(root/(name+".json"))
            print(name, [(r["task"],round(r["cpu"],2),r["status"][:75]) for r in rows],flush=True)
    write(OUT/"pilot.csv",[r for p in sorted(root.glob("*.json")) for r in json.loads(p.read_bytes())])
