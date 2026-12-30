"""233. Three published test sets under fixed and CPU-funded library searches."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from boostpaths.contrast_paths import SubspacePathBoost
from boostpaths.fast_routes import CompiledAligned
from research.contrast232 import run as prev
from research.cpu202 import bench, search
from research.official233 import panel
from research.routes167 import run as base

OUT = Path("results/233")
CAP = 768
source,LIBS = prev.source,bench.LIBS
METRICS = ("logloss","brier","auc","fraction90","top3","mask_win","cpu","paths","predict","explain")
EXTRA = ("cost","fp","fn")


def signature():
    if prev.signature()!=json.loads((prev.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed 232")
    files = ("research/official233/run.py","research/official233/panel.py","research/official233/plan.md",
             "results/232/protocol.json","results/232/manifest.json","research/routes167/run.py",
             "research/external101/run.py",*bench.FILES)
    return dict(order=list(panel.TASKS),seeds=list(panel.SEEDS),cap=CAP,libraries=list(LIBS),
                candidate=SubspacePathBoost().get_params(),sources={k:v[1] for k,v in panel.SOURCES.items()},
                files={p:source.hash_file(p) for p in files})


def jobs():
    return bench.jobs(OUT)


def prepare():
    search.warm()
    x = np.random.default_rng(233).normal(size=(320,12))
    y = (x[:,3]+x[:,1]*x[:,2]>0).astype(int)
    probe = SubspacePathBoost(n_estimators=5,random_state=233).fit(x,y)
    fast = CompiledAligned().capture(probe)
    fast.decision_function(x[:16])
    fast.explain(x[:4],reference=x[5],groups=np.arange(x.shape[1]))


def fit(job):
    task,seed,counts = job
    data,meta = panel.load(task,seed)
    x,y,test,yt,tr,va,groups = data
    prepare()
    start = time.process_time_ns()
    model = SubspacePathBoost(n_estimators=CAP,random_state=seed,mode="pure")
    model.fit(x,y,groups=groups,validation_indices=va)
    own = CompiledAligned().capture(model)
    elapsed = time.process_time_ns()-start
    print(task,seed,"pure",elapsed/1e9,flush=True)
    stats = dict(**base.info(model),path_losses=model.validation_loss_.tolist(),trace=model.lattice_,
                 gates=model.pruning_stats_.tolist(),aligned=model.aligned_counts_.tolist(),slack=model.slack_,
                 cutoff=model.threshold_,drift=model.mean_drift_,shift=model.rms_shift_)
    times = dict(target_ns=elapsed,ledger={},rows={})
    logs,controls,records = {},{},{}
    for lib in LIBS:
        fixed,tuned,logs[lib],clock = search.search(lib,seed,data,CAP,elapsed,None if counts is None else counts[lib])
        times["ledger"][lib] = clock
        controls[lib] = dict(fixed=fixed,tuned=tuned)
        print(task,seed,lib,len(logs[lib]["trials"]),clock["cost_ns"]/1e9,flush=True)

    # All choices and refits are complete. Only now evaluate test responses.
    info = {k:v for k,v in meta.items() if k not in ("task","seed")}
    info.update(base.match.profile(x,y,test,base.match.design(task,x,test,groups)))
    def score(key,label,m,details,ns):
        r = base.record(data,info,panel.SEEDS,(task,seed,label),m,details,ns/1e9)
        raw = m.decision_function(test)
        if source.digest(raw)!=r["attribution"]["raw_hash"]:
            raise ValueError("Changed predictions")
        positive = raw > (-np.log(50.) if task=="scania" else 0.)
        fp = int(np.sum(positive & (yt==0)))
        fn = int(np.sum(~positive & (yt==1)))
        r.update(fp=fp,fn=fn,cost=10*fp+500*fn if task=="scania" else 0)
        records[key],times["rows"][key] = bench.strip(r)

    score("pure","pure",own,stats,elapsed)
    for lib in LIBS:
        for phase in ("fixed","tuned"):
            key = phase+"_"+lib
            clock = times["ledger"][lib]
            ns = clock["fixed_ns" if phase=="fixed" else "full_ns"]
            m,details = controls[lib][phase]
            if phase=="tuned" and details["indices"]==list(range(6)):
                # Both ensembles are identical. Reuse the same measured pass.
                before = "fixed_"+lib
                if details!=controls[lib]["fixed"][1]:
                    raise ValueError("Unequal six-model prefix")
                records[key] = records[before]
                times["rows"][key] = dict(times["rows"][before],cpu=ns/1e9)
            else:
                score(key,lib,m,details,ns)
    result = dict(task=task,seed=seed,records=records,search=logs,cpu=times,meta=meta)
    print(task,seed,"finished",flush=True)
    return json.loads(source.encode(result))


def audit(r,lib):
    entry = r["search"][lib]
    j,t = r["seed"],r["task"]
    trials = entry["trials"]
    tm = r["cpu"]
    z = tm["ledger"][lib]
    target = tm["target_ns"]
    if entry["blocks"] or not 6<=len(trials)<=search.MAX_TRIALS or len(trials)!=len(z["clock"]):
        raise ValueError("Incomplete library")
    for i,trial in enumerate(trials):
        params,native = search.proposal(lib,r["meta"]["n_inner"],j,i,False)
        if trial["params"]!=params or native or trial["native"] or not 1<=trial["rounds"]<=trial["evaluated"]<=CAP:
            raise ValueError("Invalid trial")
        if i>=5:
            chosen = search.best_six(trials[:i+1])
            cost = search.budget(z["clock"][:i+1],chosen)
            if i+1<len(trials) and cost>=target:
                raise ValueError("Late stop")
    if cost!=z["cost_ns"] or (cost<target and len(trials)<search.MAX_TRIALS):
        raise ValueError("Early stop")
    for phase,indices in (("tuned",chosen),("fixed",list(range(6)))):
        row = r["records"][phase+"_"+lib]
        if (row["indices"]!=indices or row["path_losses"]!=[trials[i]["loss"] for i in indices]
                or row["rounds"]!=[trials[i]["rounds"] for i in indices]):
            raise ValueError("Wrong validation winners")
    return dict(task=t,seed=j,model=lib,trials=len(trials),native_fields=0,native_trials=0,native_selected=0,
                novel=sum(i>=6 for i in chosen),budget=target/1e9,counted=cost/1e9,ratio=cost/target,
                met=cost>=target,actual=z["full_ns"]/1e9,fixed=z["fixed_ns"]/1e9)


def tables(rows):
    by_task,ledger = {},[]
    for (t,s,_),r in zip(jobs(),rows,strict=True):
        if (t,s)!=(r["task"],r["seed"]):
            raise ValueError("Unexpected job")
        by_task[t,s] = r
        ledger.extend(audit(r,lib) for lib in LIBS)
    points = []
    for t in panel.TASKS:
        for phase in ("fixed","tuned"):
            for m in ("pure",*LIBS):
                key = m if m=="pure" else phase+"_"+m
                pair = []
                for s in panel.SEEDS:
                    r = by_task[t,s]
                    pair.append(dict(**r["records"][key],**r["cpu"]["rows"][key]))
                view = base.combine(pair)
                for k in ("predict","explain",*EXTRA):
                    view[k] = np.mean([a[k]["seconds"] if k=="explain" else a[k] for a in pair])
                points.append(dict(task=t,model=m,phase=phase,**{k:view[k] for k in (*METRICS,*EXTRA)}))
    df = pd.DataFrame(points)
    rank = df.groupby(["task","phase"]).logloss.rank()
    means = df.assign(rank=rank).groupby(["model","phase"],as_index=False)[[*METRICS,"rank"]].mean()
    return dict(tasks=df,means=means,budget=pd.DataFrame(ledger))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
