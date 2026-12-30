"""235. Does the proposed split add an interaction beyond lower-order effects?"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student

from boostpaths.fast_routes import CompiledAligned
from boostpaths.main_effects.model import started_path
from boostpaths.scale_paths.ensemble import CompactBoostSix, Fitter
from boostpaths.collision_paths.model import collision_path, CollisionPathBoost
from boostpaths.conditional_paths.model import conditional_path, ConditionalPathBoost
from research.contrast232 import run as prev
from research.collision234 import run as synthetic

old = prev.old
MODES = ("pure","raw","fold","conditional")

OUT = Path("results/235")
ref,source,prior,transfer = old.ref,old.source,old.prior,old.transfer
CONTROLS = ("catboost","lightgbm","xgboost")
FIELDS = old.FIELDS
jobs = old.jobs


def signature():
    if synthetic.signature()!=json.loads((synthetic.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed 234")
    files = ("research/conditional235/run.py","research/conditional235/plan.md","research/conditional235/screens.py",
             "results/234/manifest.json","results/234/protocol.json","results/234/runs.jsonl",
             "results/232/runs.jsonl","results/232/tasks.csv","research/contrast232/run.py",
             *(f"src/boostpaths/conditional_paths/{k}.py" for k in ("__init__","model","exact")))
    return dict(order=ref.order(),cap=768,modes=list(MODES),controls=list(CONTROLS),
                position=3,alpha=.005,comparisons=6,files={p:source.hash_file(p) for p in files})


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
    paths = [None if i in (3,4) else bank.path(spec,i,False) for i,spec in enumerate(specs)]
    paths[4],start = started_path(bank,specs[4],"smooth")
    records,traces = {},{}
    for mode in MODES:
        if mode=="conditional":
            paths[3],trace = conditional_path(bank)
            model = ConditionalPathBoost(random_state=s)
        else:
            paths[3],trace = collision_path(bank,mode)
            model = CollisionPathBoost(random_state=s,mode=mode)
        model.collision_ = trace
        bank.assemble(model,paths,groups,np.array([0,1]),specs,copy=True)
        model.start_ = start
        stats = dict(**identity,**prior.lock.base.info(model),path_losses=model.validation_loss_.tolist(),
                     gates=model.pruning_stats_.tolist(),cutoff=model.threshold_,slack=model.slack_,
                     drift=model.mean_drift_,shift=model.rms_shift_,aligned=model.aligned_counts_.tolist())
        snapshot = CompiledAligned().capture(model)
        record = prior.lock.base.record(data,meta,seeds,(t,s,mode),snapshot,stats,0.)
        for k in ("cpu","predict","explain"):
            record.pop(k)
        if mode=="pure":
            with (prev.OUT/"runs.jsonl").open("rb") as fp:
                control = next(a for a in map(json.loads,fp) if (a["task"],a["seed"])==(t,s))
            if json.loads(source.encode(record))!=control["records"]["pure"]:
                raise ValueError((job,"232 pure baseline mismatch"))
        records[mode],traces[mode] = record,trace
    return json.loads(source.encode(dict(task=t,seed=s,records=records,traces=traces)))


def tables(rows):
    groups,stats = {},[]
    for (t,s,o),r in zip(jobs(),rows,strict=True):
        if (t,s)!=(r["task"],r["seed"]):
            raise ValueError("Order")
        for m in MODES:
            rec,trace = r["records"][m],r["traces"][m]
            pair = dict(rec,cpu=0.,predict=0.,explain=dict(seconds=0.))
            groups.setdefault((t,m),[]).append(pair)
            for phase,tally in trace.items():
                screen = tally["screen"]
                if m!="pure" and screen!=r["traces"]["fold"][phase]["screen"]:
                    raise ValueError("Changed proposal")
                test = tally.get("conditional",screen)
                stats.append(dict(task=t,seed=s,model=m,phase=phase,rounds=tally["n"],
                                  weight=rec["weights"][3],width=screen["width"] if screen else 0,
                                  k=len(screen["fields"]) if screen else 0,
                                  accepted=int(bool(test and test["passed"])),
                                  size=test.get("size",0) if test else 0,
                                  selected=tally["selected"],root=tally["wins"][0],after=tally["after"]))
    controls = pd.read_csv(prev.OUT/"tasks.csv")
    controls = controls[controls.model.isin(CONTROLS)]
    added = pd.DataFrame([prior.lock.base.combine(pair) for pair in groups.values()])[list(ref.FIELDS)]
    added["panel"] = added.task.map({t:k for k,seq in ref.order().items() for t in seq})
    frame = pd.concat([controls,added],ignore_index=True)
    means,effects = [],[]
    for panel in ("develop","transfer","all"):
        block = frame if panel=="all" else frame[frame.panel==panel]
        means.append(block.groupby("model",as_index=False)[list(FIELDS)].mean().assign(panel=panel))
        for metric in FIELDS:
            wide = block.pivot(index="task",columns="model",values=metric)
            for name in (*MODES[:-1],*CONTROLS):
                d = wide["conditional"]-wide[name]
                pm = student.ppf(.975,len(d)-1)*d.std()/len(d)**.5
                corrected = student.ppf(1.-.025/6,len(d)-1)*d.std()/len(d)**.5
                effects.append(dict(panel=panel,metric=metric,rival=name,n=len(d),delta=d.mean(),
                                    low=d.mean()-pm,high=d.mean()+pm,
                                    adjlow=d.mean()-corrected,adjhigh=d.mean()+corrected,
                                    less=int((d< -1e-12).sum()),
                                    more=int((d>1e-12).sum())))
    return dict(tasks=frame,choices=pd.DataFrame(stats),effects=pd.DataFrame(effects),
                means=pd.concat(means,ignore_index=True))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
