"""240. Isolate lattice leaf refinement and one step of Hamming-neighbor smoothing."""
from time import process_time_ns
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student

from boostpaths.fast_routes import CompiledAligned
from boostpaths.scale_paths.ensemble import CompactBoostSix, Fitter
from boostpaths.refit_paths.model import SLOTS, shared_paths
from boostpaths.cube_paths.model import MODES, CubePathBoost, make_paths
from research.refit238 import run as prev
from research.shift239 import run as shift

OUT = Path("results/240")
ref,source,prior,transfer = prev.ref,prev.source,prev.prior,prev.transfer
CONTROLS = ("catboost","lightgbm","xgboost")
PAIRS = (tuple(("cube",m) for m in (*MODES[:-1],*CONTROLS))+
         (("lattice","axis"),("lattice","shrink"),("diagonal","lattice")))
FIELDS,cohorts = prev.FIELDS,prev.cohorts
EXTRA = ("energy","after","cost","norm","kept","survived")


def signature():
    if shift.signature()!=json.loads((shift.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed 239")
    files = ("research/cube240/run.py","research/cube240/plan.md",
             "results/239/manifest.json","results/239/protocol.json","results/239/tasks.csv",
             "results/239/runs.jsonl","results/238/runs.jsonl","results/238/tasks.csv",
             "research/shift239/run.py","research/refit238/run.py",
             *(f"src/boostpaths/cube_paths/{k}.py" for k in ("__init__","model","kernel")))
    return dict(order=ref.order(),shift=list(shift.panel.TASKS),cap=768,modes=list(MODES),
                controls=list(CONTROLS),positions=SLOTS,ridge=4.,smooth=4.,cohorts=cohorts(),
                pairs=list(map(list,PAIRS)),files={p:source.hash_file(p) for p in files})


def jobs():
    return [*((t,s,None) for t,s,_ in shift.jobs()),*prev.jobs()]


def inputs(job):
    t,s,o = job
    if t in shift.panel.TASKS:
        data,meta = shift.panel.load(t,s-shift.START)
        x,y,test,yt,tr,va,groups = data
        info = {k:v for k,v in meta.items() if k not in ("task","seed")}
        info.update(shift.base.match.profile(x,y,test,shift.base.match.design(t,x,test,groups)))
        return data,info,data,{},(s,)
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
    return data,meta,reduced,identity,seeds


def fit(job):
    t,s,o = job
    data,meta,reduced,identity,seeds = inputs(job)
    external = t in shift.panel.TASKS
    x,y,_,_,tr,val,groups = reduced
    ti,vi = CompactBoostSix(random_state=s)._split(y,val)
    bank = Fitter(x,y,ti,vi,s,768)
    specs = prior.SCALED
    paths,context,start = shared_paths(bank,specs)
    if not getattr(fit,"warmed",False):
        rng = np.random.default_rng(240)
        mx = rng.normal(size=(256,12))
        my = (mx[:,0]*mx[:,1]>0.).astype(int)
        warm = Fitter(mx,my,np.arange(202),np.arange(202,256),240,3)
        make_paths(warm,specs,"shrink",[None]*6)
        make_paths(warm,specs,"cube",[None]*6)
        fit.warmed = True
    folder = shift.OUT if external else prev.OUT
    with (folder/"runs.jsonl").open("rb") as fp:
        a = next(r for r in map(json.loads,fp) if (r["task"],r["seed"])==(t,s))
    records,traces,cpu = {},{},{}
    for mode in MODES:
        before = process_time_ns()
        trace = make_paths(bank,specs,mode,paths)
        cpu[mode] = (process_time_ns()-before)/1e9
        model = CubePathBoost(random_state=s,mode=mode)
        model._assemble(bank,paths,groups,np.array([0,1]),specs,copy=True)
        model.start_,model.context_,model.refinement_ = start,context,trace
        stats = dict(**identity,**prior.lock.base.info(model),path_losses=model.validation_loss_.tolist(),
                     gates=model.pruning_stats_.tolist(),cutoff=model.threshold_,slack=model.slack_,
                     drift=model.mean_drift_,shift=model.rms_shift_,aligned=model.aligned_counts_.tolist())
        snapshot = CompiledAligned().capture(model)
        record = prior.lock.base.record(data,meta,seeds,(t,s,mode),snapshot,stats,0.)
        for k in ("cpu","predict","explain"):
            record.pop(k)
        if mode in ("axis","shrink"):
            original = dict(a["records"][mode])
            anchor = original.pop("trace") if external else a["traces"][mode]
            if json.loads(source.encode(record))!=original or json.loads(source.encode(trace))!=anchor:
                raise ValueError((job,mode,"historical replica mismatch"))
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
                                      weight=rec["weights"][pos],**{**dict.fromkeys(EXTRA,0),**tally}))
    controls = pd.read_csv(prev.OUT/"tasks.csv")
    controls = controls[controls.model.isin(CONTROLS)]
    added = pd.DataFrame([prior.lock.base.combine(pair) for (t,m),pair in groups.items()
                          if t not in shift.panel.TASKS])[list(ref.FIELDS)]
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
    records = []
    for (t,m),part in groups.items():
        if t in shift.panel.TASKS:
            for r in part:
                e = r["attribution"]
                records.append(dict(task=t,model=m,logloss=r["logloss"],brier=r["brier"],auc=r["auc"],
                                    fraction90=e["size_sum"]/(32*e["groups"]),
                                    half_top3=e["half_hits"]/96,mask_win=e["mask_points"]/4096))
    extra = pd.DataFrame(records).groupby(["task","model"],as_index=False).mean()
    controls = pd.read_csv(shift.OUT/"tasks.csv")
    controls = controls[(controls.phase=="tuned")&controls.model.isin(CONTROLS)][extra.columns]
    return dict(tasks=frame,choices=pd.DataFrame(stats),effects=pd.DataFrame(effects),
                means=pd.concat(means,ignore_index=True),shift=pd.concat([extra,controls],ignore_index=True))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
