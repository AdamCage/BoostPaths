"""239. Out-of-fold scores and CPU-funded baselines for three external domains."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from boostpaths.refit_paths import RefitPathBoost
from boostpaths.fast_routes import CompiledAligned
from research.refit238 import run as prev
from research.cpu202 import bench, search
from research.shift239 import panel
from research.routes167 import run as base

OUT = Path("results/239")
CAP = 768
source,LIBS = prev.source,bench.LIBS
CANDIDATES = ("axis","shrink")
METRICS = ("logloss","brier","auc","fraction90","half_top3","mask_win","cpu","paths","predict","explain")
START = 239011


def signature():
    if prev.signature()!=json.loads((prev.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed 238")
    files = ("research/shift239/run.py","research/shift239/panel.py","research/shift239/plan.md",
             "results/238/protocol.json","results/238/manifest.json","research/refit238/run.py",
             "research/routes167/run.py","research/external101/run.py",*bench.FILES)
    return dict(order=list(panel.TASKS),start=START,blocks={t:list(panel.BLOCKS[t]) for t in panel.TASKS},
                cap=CAP,libraries=list(LIBS),candidates=list(CANDIDATES),
                sources={k:v[1] for k,v in panel.SOURCES.items()},files={p:source.hash_file(p) for p in files})


def jobs():
    journal = OUT/"runs.jsonl"
    counts = {}
    if journal.exists():
        for r in map(json.loads,journal.read_bytes().splitlines()):
            counts[r["task"],r["seed"]] = {m:len(r["search"][m]["trials"]) for m in LIBS}
    return [(t,START+fold,counts.get((t,START+fold)))
            for t in panel.TASKS for fold in range(len(panel.BLOCKS[t]))]


def prepare():
    search.warm()
    x = np.random.default_rng(239).normal(size=(320,12))
    y = (x[:,3]+x[:,1]*x[:,2]>0).astype(int)
    probe = RefitPathBoost(n_estimators=5,random_state=239).fit(x,y)
    fast = CompiledAligned().capture(probe)
    fast.decision_function(x[:16])
    fast.explain(x[:4],reference=x[5],groups=np.arange(x.shape[1]))


def fit(job):
    task,seed,counts = job
    data,meta = panel.load(task,seed-START)
    x,y,test,yt,tr,va,groups = data
    prepare()
    candidate_ns,own,stats = {},{},{}
    for mode in CANDIDATES:
        start = time.process_time_ns()
        model = RefitPathBoost(n_estimators=CAP,random_state=seed,mode=mode)
        model.fit(x,y,groups=groups,validation_indices=va)
        own[mode] = CompiledAligned().capture(model)
        candidate_ns[mode] = time.process_time_ns()-start
        print(task,seed,mode,candidate_ns[mode]/1e9,flush=True)
        stats[mode] = dict(**base.info(model),path_losses=model.validation_loss_.tolist(),
                           trace=model.refinement_,gates=model.pruning_stats_.tolist(),
                           aligned=model.aligned_counts_.tolist(),slack=model.slack_,cutoff=model.threshold_,
                           drift=model.mean_drift_,shift=model.rms_shift_)
    elapsed = max(candidate_ns.values())
    times = dict(target_ns=elapsed,candidate_ns=candidate_ns,ledger={},rows={})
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
        r = base.record(data,info,(seed,),(task,seed,label),m,details,ns/1e9)
        raw = m.decision_function(test)
        if source.digest(raw)!=r["attribution"]["raw_hash"]:
            raise ValueError("Changed predictions")
        records[key],times["rows"][key] = bench.strip(r)

    for mode in CANDIDATES:
        score(mode,mode,own[mode],stats[mode],candidate_ns[mode])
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
    points,ledger = [],[]
    for (t,s,_),r in zip(jobs(),rows,strict=True):
        if (t,s)!=(r["task"],r["seed"]):
            raise ValueError("Unexpected job")
        ledger.extend(audit(r,lib) for lib in LIBS)
        for phase in ("fixed","tuned"):
            for m in (*CANDIDATES,*LIBS):
                key = m if m in CANDIDATES else phase+"_"+m
                rec,tm = r["records"][key],r["cpu"]["rows"][key]
                e = rec["attribution"]
                n = e["n"]
                if not e["eligible"] or n!=32:
                    raise ValueError("Incomplete attribution game")
                points.append(dict(task=t,seed=s,model=m,phase=phase,n_test=rec["n_test"],
                                   logloss=rec["logloss"],brier=rec["brier"],auc=rec["auc"],
                                   fraction90=e["size_sum"]/(n*e["groups"]),
                                   half_top3=e["half_hits"]/(3*n),mask_win=e["mask_points"]/(n*128),
                                   cpu=tm["cpu"],paths=1./np.sum(np.square(rec["weights"])),
                                   predict=tm["predict"],explain=tm["explain"]["seconds"]))
    folds = pd.DataFrame(points)
    tasks = folds.groupby(["task","model","phase"],as_index=False)[list(METRICS)].mean()
    tasks["rank"] = tasks.groupby(["task","phase"]).logloss.rank()
    means = tasks.groupby(["model","phase"],as_index=False)[[*METRICS,"rank"]].mean()
    return dict(folds=folds,tasks=tasks,means=means,budget=pd.DataFrame(ledger))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
