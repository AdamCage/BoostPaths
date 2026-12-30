"""Direct public API refits on development tasks, with isolated large-task runs."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
import time

from research.six116 import run as tune
from research.large102 import run as large
from boostpaths.paired import PairedTableBoost
import numpy as np
import pandas as pd

OUT = Path("results/117")
source, bench = tune.source,tune.bench
METHODS = ("joint","restored")
ARCHIVES = (bench.ROOT/"runs.jsonl.gz",large.ARCHIVE)
KEEP = (0,1,3,4,5)


def estimator(name,seed,length=768):
    return PairedTableBoost(mode="joint" if name=="joint" else "compact",
                            n_estimators=length,random_state=seed)


def signature():
    files = ("src/boostpaths/paired.py","research/paired117/run.py","research/paired117/plan.md",
             "research/large102/panel.py","research/large102/run.py","results/116/means.csv",
             "results/100/runs.jsonl.gz","results/102/runs.jsonl")
    return dict(models={k:estimator(k,0).get_params() for k in METHODS},
                previous=tune.signature(),sources={k:source.hash_file(k) for k in files})


def archived():
    with gzip.open(ARCHIVES[0],"rt") as file:
        small = [dict(r,panel=100) for r in map(json.loads,file) if r["model"] in bench.METHODS]
    return small+[dict(r,panel=102,seed=large.SEED) for r in
                  map(json.loads,ARCHIVES[1].read_bytes().splitlines())]


def jobs():
    refs = [r for r in archived() if r["model"]=="compact_six"]
    refs.sort(key=lambda r:(-r["panel"],-r["cpu"]))
    return [(r["panel"],r["task"],r["seed"],name) for r in refs for name in METHODS]


def train(panel,task,seed,name):
    if panel==102:
        x,y,test,yt = large.panel.load_split(task,seed)
        groups = np.arange(x.shape[1])
    else:
        from research.holdout100.panel import load_design
        d = load_design(task,seed)
        x,y,test,yt,groups = d.x,d.y,d.test,d.yt,d.groups
    tr,val = bench.previous.split(x,y,seed)
    # Compile the small and wide predicate kernels outside the timing window.
    warm = np.random.default_rng(42).normal(size=(128,16))
    estimator("joint",1,2).fit(warm,np.arange(128)%2)
    start = time.process_time()
    model = estimator(name,seed).fit(x,y,validation_indices=val)
    cpu = time.process_time()-start
    start = time.perf_counter()
    raw = model.decision_function(test)
    predict = time.perf_counter()-start
    rss = large.peak_mib() if panel==102 else None
    start = time.perf_counter()
    base,phi = model.explain(test[:8],reference=x[0],groups=groups)
    explain = time.perf_counter()-start
    error = float(np.max(np.abs(base+phi.sum(1)-raw[:len(phi)])))
    return dict(panel=panel,task=task,model=name,seed=seed,
                n_train=len(x),n_test=len(test),features=x.shape[1],
                data_hash=source.digest(x,y,test,yt),split_hash=source.digest(tr,val),
                raw_hash=source.digest(raw),phi_hash=source.digest(phi),
                unchanged=source.digest(*(model.validation_curves_[i] for i in KEEP)),
                rounds=model.rounds_.tolist(),weights=model.weights_.tolist(),
                evaluated=list(map(len,model.validation_curves_)),error=error,
                cpu=cpu,predict=predict,explain=explain,rss=rss,**bench.previous.metrics(raw,yt))


def fit(job):
    if job[0]!=102:
        return train(*job)
    res = subprocess.run([sys.executable,"-m","research.paired117.run","--isolated",*map(str,job)],
                         capture_output=True,text=True)
    if res.returncode:
        raise RuntimeError(res.stderr[-3000:])
    return json.loads(res.stdout.strip().splitlines()[-1])


def tables(rows):
    if [(r["panel"],r["task"],r["seed"],r["model"]) for r in rows]!=jobs() or len(rows)!=168:
        raise ValueError("Missing or repeated fits")
    history = archived()
    refs = {(r["panel"],r["task"],r["seed"]):r for r in history if r["model"]=="compact_six"}
    curves = {}
    for r in rows:
        key = r["panel"],r["task"],r["seed"]
        if any(r[k]!=refs[key][k] for k in ("data_hash","split_hash","n_train","n_test","features")):
            raise ValueError(("Changed design",key))
        check = (r["unchanged"],*[r[s][i] for s in ("rounds","evaluated") for i in KEEP])
        if check!=curves.setdefault(key,check) or not 0<=r["error"]<1e-8:
            raise ValueError(("Unexpected path or decomposition",key))
    fits = pd.DataFrame([{k:r.get(k) for k in ("panel","task","seed","model","n_train","n_test",
                   "logloss","auc","brier","cpu","predict","explain","error")} |
                   dict(weight3=r["weights"][2],rss=r.get("rss",r.get("peak_mib")))
                  for r in rows+history])
    tasks = fits.groupby(["panel","task","model"],as_index=False).mean(numeric_only=True)
    tasks["rank"] = tasks.groupby(["panel","task"]).logloss.rank()
    means = tasks.drop(columns=["seed","n_train","n_test","error"]).groupby(
        ["panel","model"],as_index=False).mean(numeric_only=True)
    effects = []
    for p,frame in tasks.groupby("panel"):
        loss = frame.pivot(index="task",columns="model",values="logloss")
        for ctrl in ("restored",*bench.METHODS):
            effects.append(dict(panel=int(p),reference=ctrl,
                             **bench.contrast(loss.joint,loss[ctrl],1-.05/6)))
    return dict(fits=fits,tasks=tasks,means=means,effects=pd.DataFrame(effects))


if __name__=="__main__":
    if "--isolated" in sys.argv:
        _,_,panel,task,seed,name = sys.argv
        print(json.dumps(train(int(panel),task,int(seed),name)))
    else:
        source.run(OUT,signature,jobs,fit,tables)
