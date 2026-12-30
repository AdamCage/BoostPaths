"""231. Integrate pruned orders and pure interactions on one six-bit path."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student

from boostpaths.fast_routes import CompiledAligned
from boostpaths.main_effects import MainEffectBoost
from boostpaths.main_effects.model import started_path
from boostpaths.scale_paths.ensemble import CompactBoostSix, Fitter
from boostpaths.lattice_paths import LatticePathBoost
from boostpaths.lattice_paths.model import lattice_path
from research.start230 import run as prev

old = prev.old

OUT = Path("results/231")
ref,source,prior,transfer = old.ref,old.source,old.prior,old.transfer
MODES = ("smooth","chain","order","pure","joint")
CONTROLS = old.CONTROLS
FIELDS = old.FIELDS
jobs = old.jobs


def signature():
    if prev.signature()!=json.loads((prev.OUT/"protocol.json").read_bytes()):
        raise ValueError("230 sources changed")
    files = ("research/lattice231/run.py","research/lattice231/plan.md","results/230/manifest.json",
             "results/230/protocol.json","results/230/runs.jsonl","results/230/tasks.csv",
             *(f"src/boostpaths/lattice_paths/{k}.py" for k in ("__init__","model","integral","search","table")))
    return dict(order=ref.order(),cap=768,modes=list(MODES),controls=list(CONTROLS),
                position=3,depth=6,ridge=3.,power=.5,rate=.16,prior=.65,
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
    paths = [None if i in (3,4) else bank.path(spec,i,False) for i,spec in enumerate(specs)]
    paths[4],start = started_path(bank,specs[4],"smooth")
    records,traces = {},{}
    for mode in MODES:
        if mode=="smooth":
            paths[3],trace = bank.path(specs[3],3,False),None
            model = MainEffectBoost(random_state=s)
        else:
            paths[3],trace = lattice_path(bank,mode)
            model = LatticePathBoost(random_state=s,mode=mode)
            model.lattice_ = trace
        bank.assemble(model,paths,groups,np.array([0,1]),specs,copy=True)
        model.start_ = start
        stats = dict(**identity,**prior.lock.base.info(model),path_losses=model.validation_loss_.tolist(),
                     gates=model.pruning_stats_.tolist(),cutoff=model.threshold_,slack=model.slack_,
                     drift=model.mean_drift_,shift=model.rms_shift_,aligned=model.aligned_counts_.tolist())
        snapshot = CompiledAligned().capture(model)
        record = prior.lock.base.record(data,meta,seeds,(t,s,mode),snapshot,stats,0.)
        for k in ("cpu","predict","explain"):
            record.pop(k)
        if mode=="smooth":
            before = list(map(json.loads,(prev.OUT/"runs.jsonl").read_bytes().splitlines()))
            control = next(a["records"]["smooth"] for a in before if (a["task"],a["seed"])==(t,s))
            if json.loads(source.encode(record))!=control:
                raise ValueError((job,"230 baseline mismatch"))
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
            if trace is not None:
                part = trace["full"]
                stats.append(dict(task=t,seed=s,model=m,rounds=rec["rounds"][3],weight=rec["weights"][3],
                                  path_loss=rec["path_losses"][3],**{k:part[k] for k in (
                                      "n","bits","proposals","splits","pairs","root","root_pair","evidence","mapped")}))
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
            for name in (*CONTROLS,"smooth","pure","order","chain"):
                d = wide["joint"]-wide[name]
                pm = student.ppf(.975,len(d)-1)*d.std()/len(d)**.5
                corrected = student.ppf(1.-.025/8,len(d)-1)*d.std()/len(d)**.5
                effects.append(dict(panel=panel,metric=metric,rival=name,n=len(d),delta=d.mean(),
                                    low=d.mean()-pm,high=d.mean()+pm,
                                    adjlow=d.mean()-corrected,adjhigh=d.mean()+corrected,
                                    less=int((d< -1e-12).sum()),
                                    more=int((d>1e-12).sum())))
    return dict(tasks=frame,choices=pd.DataFrame(stats),effects=pd.DataFrame(effects),
                means=pd.concat(means,ignore_index=True))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
