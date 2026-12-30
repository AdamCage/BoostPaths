"""238. Refine existing leaf values and test whether the large-task deficit shrinks."""
from time import process_time_ns
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student

from boostpaths.fast_routes import CompiledAligned
from boostpaths.scale_paths.ensemble import CompactBoostSix, Fitter
from boostpaths.refit_paths.model import MODES, SLOTS, RefitPathBoost, refit_path, shared_paths
from research.context237 import run as prev

old = prev.old

OUT = Path("results/238")
ref,source,prior,transfer = old.ref,old.source,old.prior,old.transfer
CONTROLS = ("pure","catboost","lightgbm","xgboost")
PAIRS = (tuple(("shrink",m) for m in (*MODES[:-1],*CONTROLS))+
         (("triple","once"),("triple","axis"),("faster","axis")))
FIELDS = old.FIELDS
jobs = old.jobs


def cohorts():
    cap, large = {}, set()
    with Path("results/235/runs.jsonl").open("rb") as fp:
        for record in map(json.loads,fp):
            r = record["records"]["pure"]
            if r["n_train"]>=10000:
                large.add(r["task"])
                mass = sum(w for w,n in zip(r["weights"],r["evaluated"],strict=True) if n==768)
                cap.setdefault(r["task"],[]).append(mass)
    hard = {t for t,weights in cap.items() if np.mean(weights)>.5}
    return dict(large=sorted(large),cap=sorted(hard),rest=sorted(large-hard))


def signature():
    if prev.signature()!=json.loads((prev.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed 237")
    files = ("research/refit238/run.py","research/refit238/plan.md",
             "results/237/manifest.json","results/237/protocol.json","results/237/tasks.csv",
             "results/237/runs.jsonl","results/235/runs.jsonl","research/context237/run.py",
             *(f"src/boostpaths/refit_paths/{k}.py" for k in ("__init__","model","kernel")))
    return dict(order=ref.order(),cap=768,modes=list(MODES),controls=list(CONTROLS),
                positions=SLOTS,ridge=4.,cohorts=cohorts(),pairs=list(map(list,PAIRS)),
                files={p:source.hash_file(p) for p in files})


def fit(job):
    t,s,o = job
    if o is None:
        data,meta = transfer.panel.load(t)
        reduced,identity = transfer.bench.design(data,t,s)
        seeds = transfer.panel.seal.SEEDS
    else:
        data,meta,reduced,ix,seeds = prior.prior.inputs(t,s,o)
        identity = dict(training_hash=source.digest(ix,*reduced[4:6]),retained=len(ix))
    initial = ref.original()[t,s]
    for k in ("data_hash","split_hash","design_hash","groups_hash","training_hash","retained"):
        if initial[k]!={**meta,**identity}[k]:
            raise ValueError((job,"input",k))
    x,y,_,_,tr,val,groups = reduced
    ti,vi = CompactBoostSix(random_state=s)._split(y,val)
    bank = Fitter(x,y,ti,vi,s,768)
    specs = prior.SCALED
    paths,context,start = shared_paths(bank,specs)
    # Exercise both estimators and the new numerical kernel before timing.
    if not getattr(fit,"warmed",False):
        rng = np.random.default_rng(238)
        mx = rng.normal(size=(256,12))
        my = (mx[:,0]*mx[:,1]>0.).astype(int)
        warm = Fitter(mx,my,np.arange(202),np.arange(202,256),238,3)
        for pos in SLOTS.values():
            refit_path(warm,specs[pos],"shrink")
        fit.warmed = True
    records,traces,cpu = {},{},{}
    for mode in MODES:
        trace = {}
        before = process_time_ns()
        for name,pos in SLOTS.items():
            paths[pos],trace[name] = refit_path(bank,specs[pos],mode)
        cpu[mode] = (process_time_ns()-before)/1e9
        model = RefitPathBoost(random_state=s,mode=mode)
        model._assemble(bank,paths,groups,np.array([0,1]),specs,copy=True)
        model.start_,model.context_,model.refinement_ = start,context,trace
        stats = dict(**identity,**prior.lock.base.info(model),path_losses=model.validation_loss_.tolist(),
                     gates=model.pruning_stats_.tolist(),cutoff=model.threshold_,slack=model.slack_,
                     drift=model.mean_drift_,shift=model.rms_shift_,aligned=model.aligned_counts_.tolist())
        snapshot = CompiledAligned().capture(model)
        record = prior.lock.base.record(data,meta,seeds,(t,s,mode),snapshot,stats,0.)
        for k in ("cpu","predict","explain"):
            record.pop(k)
        if mode=="axis":
            with (prev.OUT/"runs.jsonl").open("rb") as fp:
                a = next(r for r in map(json.loads,fp) if (r["task"],r["seed"])==(t,s))
            if json.loads(source.encode(record))!=a["records"]["axis"]:
                raise ValueError((job,"237 axis replica mismatch"))
        records[mode],traces[mode] = record,trace
    return json.loads(source.encode(dict(task=t,seed=s,records=records,traces=traces,cpu=cpu)))


def tables(rows):
    groups,stats = {},[]
    for (t,s,o),r in zip(jobs(),rows,strict=True):
        if (t,s)!=(r["task"],r["seed"]):
            raise ValueError("Order")
        for m in MODES:
            rec,trace = r["records"][m],r["traces"][m]
            pair = dict(rec,cpu=0.,predict=0.,explain=dict(seconds=0.))
            groups.setdefault((t,m),[]).append(pair)
            for name,pos in SLOTS.items():
                for phase,tally in trace[name].items():
                    stats.append(dict(task=t,seed=s,model=m,path=name,phase=phase,
                                      weight=rec["weights"][pos],**tally))
    controls = pd.read_csv(prev.OUT/"tasks.csv")
    controls = controls[controls.model.isin(CONTROLS)]
    added = pd.DataFrame([prior.lock.base.combine(pair) for pair in groups.values()])[list(ref.FIELDS)]
    added["panel"] = added.task.map({t:k for k,seq in ref.order().items() for t in seq})
    frame = pd.concat([controls,added],ignore_index=True)
    means,effects = [],[]
    for panel,tasks in {**ref.order(),"all":frame.task.unique(),**cohorts()}.items():
        block = frame[frame.task.isin(tasks)]
        means.append(block.groupby("model",as_index=False)[list(FIELDS)].mean().assign(panel=panel))
        for metric in FIELDS:
            wide = block.pivot(index="task",columns="model",values=metric)
            for left,name in PAIRS:
                d = wide[left]-wide[name]
                pm = student.ppf(.975,len(d)-1)*d.std()/len(d)**.5
                corrected = student.ppf(1.-.025/len(PAIRS),len(d)-1)*d.std()/len(d)**.5
                effects.append(dict(panel=panel,metric=metric,model=left,rival=name,n=len(d),delta=d.mean(),
                                    low=d.mean()-pm,high=d.mean()+pm,
                                    adjlow=d.mean()-corrected,adjhigh=d.mean()+corrected,
                                    less=int((d< -1e-12).sum()),
                                    more=int((d>1e-12).sum())))
    return dict(tasks=frame,choices=pd.DataFrame(stats),effects=pd.DataFrame(effects),
                means=pd.concat(means,ignore_index=True))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
