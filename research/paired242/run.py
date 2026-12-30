"""242. Combine six paths by entropy maximization over small ensembles."""
from time import process_time_ns
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student

from boostpaths.fast_routes import CompiledAligned
from boostpaths.scale_paths.ensemble import CompactBoostSix, Fitter
from boostpaths.paired_paths.model import TuplePathBoost, build_paths, MODES
from research.hinge241 import run as prev

OUT = Path("results/242")
ref, source, prior, shift = prev.ref, prev.source, prev.prior, prev.shift
CONTROLS = prev.CONTROLS
PAIRS = (tuple(("four",m) for m in ("axis","pair","tight","matched","stack","uniform",*CONTROLS))+
         tuple(("hinge_four",m) for m in ("hinge","hinge_matched","hinge_stack","four"))+
         (("pair","axis"),("tight","axis")))
FIELDS, cohorts = prev.FIELDS, prev.cohorts
jobs = prev.jobs


def signature():
    if prev.signature() != json.loads((prev.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed 241")
    files = ("research/paired242/run.py", "research/paired242/plan.md",
             "results/241/manifest.json", "results/241/protocol.json", "results/241/runs.jsonl",
             "results/241/tasks.csv", "results/239/tasks.csv", "research/hinge241/run.py",
             "src/boostpaths/scale_paths/weights.py", "src/boostpaths/stable_duo.py",
             *(f"src/boostpaths/paired_paths/{k}.py" for k in ("__init__", "model", "weights", "margins")))
    return dict(order=ref.order(), shift=list(shift.panel.TASKS), cap=768, modes=list(MODES),
                controls=list(CONTROLS), cohorts=cohorts(), strength=4.,
                rules={k:list(v) for k,v in MODES.items()},
                pairs=list(map(list,PAIRS)), files={p:source.hash_file(p) for p in files})


def fit(job):
    t, s, o = job
    data, meta, reduced, identity, seeds = prev.prev.inputs(job)
    x, y, _, _, tr, val, groups = reduced
    ti, vi = CompactBoostSix(random_state=s)._split(y, val)
    bank = Fitter(x, y, ti, vi, s, 768)
    specs = prior.SCALED
    paths, context, start, pieces = build_paths(bank,specs)
    with (prev.OUT/"runs.jsonl").open("rb") as fp:
        a = next(r for r in map(json.loads, fp) if (r["task"],r["seed"])==(t,s))
    records, stats, cpu = {}, {}, {}
    losses = {name:{} for name in ("axis","hinge")}
    for mode,(base,rule) in MODES.items():
        model = TuplePathBoost(random_state=s,mode=mode)
        model.start_, model.context_ = start, context
        tick = process_time_ns()
        model._finish_weighted(bank,paths,groups,np.array([0,1]),specs,pieces,copy=True)
        cpu[mode] = dict(assembly=(process_time_ns()-tick)/1e9,weight_wall=model.weight_seconds_)
        details = dict(**identity, **prior.lock.base.info(model), path_losses=model.validation_loss_.tolist(),
                       gates=model.pruning_stats_.tolist(), cutoff=model.threshold_, slack=model.slack_,
                       drift=model.mean_drift_, shift=model.rms_shift_, aligned=model.aligned_counts_.tolist())
        snapshot = CompiledAligned().capture(model)
        record = prior.lock.base.record(data,meta,seeds,(t,s,mode),snapshot,details,0.)
        for k in ("cpu","predict","explain"):
            record.pop(k)
        if mode in ("axis","hinge"):
            if (json.loads(source.encode(record))!=a["records"][mode] or
                    json.loads(source.encode(model.refinement_))!=a["traces"][mode]):
                raise ValueError((job,mode,"historical replica mismatch"))
        if rule in ("pair","four"):
            losses[base][str(model.certificate_["k"])] = model.tuple_losses_.tolist()
        if rule=="stack":
            losses[base]["gradient"] = model.stack_gradient_.tolist()
        records[mode],stats[mode] = record, model.certificate_
    return json.loads(source.encode(dict(task=t,seed=s,records=records,losses=losses,stats=stats,cpu=cpu)))


def tables(rows):
    groups,stats = {},[]
    for (t,s,o),r in zip(jobs(),rows,strict=True):
        if (t,s)!=(r["task"],r["seed"]):
            raise ValueError("Order")
        for m in MODES:
            rec = r["records"][m]
            pair = dict(rec,cpu=0.,predict=0.,explain=dict(seconds=0.))
            groups.setdefault((t,m),[]).append(pair)
            stats.append(dict(task=t,seed=s,model=m,second=rec["weights"][1],
                              **r["stats"][m],**r["cpu"][m]))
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
    return dict(tasks=frame,weights=pd.DataFrame(stats),effects=pd.DataFrame(effects),
                means=pd.concat(means,ignore_index=True),shift=pd.concat([extra,controls],ignore_index=True))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
