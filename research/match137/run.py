"""Give each library the same perturbed path weighting on the shared numeric input."""
from functools import lru_cache
import gzip
import json
from pathlib import Path

from research.holdout131 import bench
from research.joint115 import run as source
from boostpaths.adaptive_paths import evidence
import numpy as np
import pandas as pd

OUT = Path("results/137")
old,lib = bench.matched,bench.matched.baselines
LIBS = bench.run.BASELINES


def trajectory(name,params,a,b,x,y,limit=768):
    # Keep evaluation tails through the same patience rule, even after the best tree.
    if name=="catboost":
        model,history = lib._train(name,dict(params,use_best_model=False),a,b,limit,(x,y))
        path = model.staged_predict(x,prediction_type="RawFormulaVal",thread_count=1)
        trace = np.array([v.copy() for v in path])
    elif name=="lightgbm":
        lgb,logs = lib.lgb,{}
        train = lgb.Dataset(a,label=b)
        model = lgb.train(params,train,num_boost_round=limit,keep_training_booster=True,
                          valid_sets=[lgb.Dataset(x,label=y,reference=train)],valid_names=["val"],
                          callbacks=[lgb.record_evaluation(logs),lgb.early_stopping(lib.PATIENCE,verbose=False)])
        history = logs["val"]["binary_logloss"]
        trace = np.empty((len(history),len(x)))
        # A failed split may leave the tree count unchanged. Such a trajectory is flat.
        for i in range(len(history)):
            if i>=model.current_iteration():
                trace[i] = trace[i-1]
            else:
                trace[i] = model.predict(x,raw_score=True,num_threads=1,start_iteration=i,num_iteration=1)
                if i:
                    trace[i] += trace[i-1]
    elif name=="xgboost":
        model,history = lib._train(name,params,a,b,limit,(x,y))
        valid = lib.xgb.DMatrix(x,nthread=1)
        trace = np.array([model.predict(valid,output_margin=True,iteration_range=(0,i))
                          for i in range(1,len(history)+1)],float)
    else:
        raise ValueError("Unexpected library")
    curve = np.asarray(history,float)
    if trace.shape!=(len(curve),len(y)):
        raise ValueError("Truncated validation trace")
    check = np.mean(np.logaddexp(0.,trace)-y*trace,axis=1)
    error = float(abs(check-curve).max())
    if not error<1e-5:
        raise ValueError((name,"validation loss mismatch",error,curve[np.argmax(abs(check-curve))]))
    return curve,trace,error


@lru_cache(maxsize=1)
def archive():
    with gzip.open(bench.ROOT/"runs.jsonl.gz","rt") as file:
        return {(r["task"],r["seed"],r["model"]):r for r in map(json.loads,file)}


def jobs():
    panel = bench.locked(False)[0]
    return [(t,s,k) for k in LIBS for t in sorted(panel["tasks"],key=lambda t:-panel["rows"][t])
            for s in bench.SEEDS]


def signature():
    return dict(control=bench.locked(False)[1],files={f:source.hash_file(f) for f in
        ("results/131/runs.jsonl.gz","research/match137/run.py","research/match137/plan.md")})


def choose(curves,trace,y,seed):
    weights,q = evidence(curves,trace,y,16,seed)
    rounds = list(map(len,q))
    i = int(np.argmin([v.min() for v in curves]))
    best = int(curves[i].argmin())+1
    return weights,rounds,i,best


def fit(job):
    t,s,name = job
    ref = archive()[job]
    meta,data,_ = bench.prepare(t,s,bool(ref["categorical"]))
    if any(v!=ref[k] for k,v in meta.items()):
        raise ValueError("Different numerical inputs")
    x,y,test,yt,tr,val,_,_ = data
    settings = old.configs(name,len(tr),s)
    curves,trace,errors = zip(*(trajectory(name,p,x[tr],y[tr],x[val],y[val]) for p in settings))
    if bench.digest(*curves)!=ref["curves_hash"]:
        raise ValueError((t,s,name,"different library curve"))
    w,n,i,best = choose(curves,trace,y[val],s)
    paths = tuple(lib._train(name,p,x,y,length)[0] for p,length in zip(settings,n,strict=True))
    single = paths[i] if best==n[i] else lib._train(name,settings[i],x,y,best)[0]
    def report(models,weights):
        raw = old._Control(name,models,weights).decision_function(test)
        return dict(raw_hash=bench.digest(raw),**bench.previous.metrics(raw,yt))
    return dict(task=t,seed=s,model=name,data_hash=meta["data_hash"],curves_hash=bench.digest(*curves),
                trace_hash=bench.digest(*trace),error=max(errors),weights=w.tolist(),rounds=n,
                path=i+1,best=best,matched=report(paths,w),minimum=report((single,),np.ones(1)))


def tables(data):
    if [(r["task"],r["seed"],r["model"]) for r in data]!=jobs():
        raise ValueError("Incomplete coverage")
    records = []
    for r in data:
        t,s,m = r["task"],r["seed"],r["model"]
        ref = archive()[t,s,m]
        if (any(r[k]!=ref[k] for k in ("data_hash","curves_hash")) or not r["error"]<1e-5 or
                len(r["weights"])!=6 or min(r["weights"])<0 or abs(sum(r["weights"])-1)>1e-10 or
                not 1<=r["best"]<=ref["evaluated"][r["path"]-1] or
                not all(1<=n<=a for n,a in zip(r["rounds"],ref["evaluated"],strict=True))):
            raise ValueError("Inconsistent library comparison")
        for rule,metrics in (("matched",r["matched"]),("minimum",r["minimum"]),("original",ref)):
            records.append(dict(task=t,model=m,rule=rule,adaptive=archive()[t,s,"adaptive"]["logloss"],
                                **{k:metrics[k] for k in ("logloss","auc","brier")}))
    tasks = pd.DataFrame(records).groupby(["model","rule","task"],as_index=False).mean()
    means = tasks.drop(columns="task").groupby(["rule","model"],as_index=False).mean()
    means = means.sort_values("logloss")
    effects = []
    for (m,rule),frame in tasks.groupby(["model","rule"]):
        z = frame.set_index("task")
        effects.append(dict(reference=m,rule=rule,**bench.previous.paired(z.adaptive,z.logloss,1-.05/3)))
    return dict(tasks=tasks,means=means,effects=pd.DataFrame(effects))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
