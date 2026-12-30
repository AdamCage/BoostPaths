"""227. Compete on every round of the second path."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student

from boostpaths.fast_routes import CompiledAligned
from boostpaths.step_switch.model import (CompetingRouteBoost, Fitter, CompactBoostSix, combine,
                                            competing_path, search)
from research.step226 import run as old

OUT = Path("results/227")
ref,source,prior,transfer = old.ref,old.source,old.prior,old.transfer
MODES = ("plain","pair","switch","all")
CONTROLS = ("scaled",*prior.LIBS)
FIELDS = ref.FIELDS[2:]
jobs = ref.jobs


def signature():
    if old.signature()!=json.loads((old.OUT/"protocol.json").read_bytes()):
        raise ValueError("226 sources changed")
    files = ("research/compete227/run.py","research/compete227/plan.md","results/226/manifest.json",
             "results/226/protocol.json","results/223/tasks.csv",
             *(f"src/boostpaths/step_switch/{k}.py" for k in ("__init__","model","table","candidates")))
    return dict(order=ref.order(),cap=768,modes=list(MODES),controls=list(CONTROLS),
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
    rule = search(bank.inner,y[ti],groups,s)
    specs = prior.SCALED
    paths = [None if i==1 else bank.path(spec,i,False) for i,spec in enumerate(specs)]
    records,traces = {},{}
    for mode in MODES:
        changed,trace = competing_path(bank,specs[1],None if mode=="plain" else rule,mode)
        paths[1] = changed
        model = CompetingRouteBoost(random_state=s,mode=mode)
        combine(model,bank,paths,groups,np.array([0,1]),specs,trace,copy=True)
        stats = dict(**identity,**prior.lock.base.info(model),path_losses=model.validation_loss_.tolist(),
                     gates=model.pruning_stats_.tolist(),cutoff=model.threshold_,slack=model.slack_,
                     drift=model.mean_drift_,shift=model.rms_shift_,aligned=model.aligned_counts_.tolist())
        snapshot = CompiledAligned().capture(model)
        record = prior.lock.base.record(data,meta,seeds,(t,s,mode),snapshot,stats,0.)
        for k in ("cpu","predict","explain"):
            record.pop(k)
        if mode=="plain" or rule is None:
            if any(record[k]!=initial[k] for k in ("pred_hash","rounds","weights","curves_hash","path_losses")):
                raise ValueError((job,mode,"baseline mismatch"))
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
            stats.append(dict(task=t,seed=s,model=m,rounds=rec["rounds"][1],weight=rec["weights"][1],
                   **{name:trace["sequence"].count(name) for name in old.MODELS[1:-1]}))
    controls = pd.read_csv(ref.OUT/"tasks.csv")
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
            for name in (*CONTROLS,"pair","switch"):
                d = wide["all"]-wide[name]
                pm = student.ppf(.975,len(d)-1)*d.std()/len(d)**.5
                effects.append(dict(panel=panel,metric=metric,rival=name,n=len(d),delta=d.mean(),
                                    low=d.mean()-pm,high=d.mean()+pm,less=int((d< -1e-12).sum()),
                                    more=int((d>1e-12).sum())))
    return dict(tasks=frame,choices=pd.DataFrame(stats),effects=pd.DataFrame(effects),
                means=pd.concat(means,ignore_index=True))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
