"""241. Branch-dependent thresholds with a geometric cost for displacement."""
from time import process_time_ns
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student

from boostpaths.fast_routes import CompiledAligned
from boostpaths.scale_paths.ensemble import CompactBoostSix, Fitter
from boostpaths.refit_paths.model import SLOTS, shared_paths
from boostpaths.hinge_paths.model import HingePathBoost, make_path, MODES, PAIRING, RECIPES
from research.cube240 import run as prev

OUT = Path("results/241")
ref, source, prior, shift = prev.ref, prev.source, prev.prior, prev.shift
CONTROLS = prev.CONTROLS
PAIRS = (tuple(("hinge", m) for m in (*MODES[:6], *CONTROLS))+
         (("wide", "replica"), ("slow", "wide"), ("free", "slow"), ("duet", "hinge")))
FIELDS, cohorts = prev.FIELDS, prev.cohorts
EXTRA = ("pairs", "moved", "distance", "surplus", "cost", "roots", "width")
jobs = prev.jobs


def signature():
    if prev.signature() != json.loads((prev.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed 240")
    files = ("research/hinge241/run.py", "research/hinge241/plan.md",
             "results/240/manifest.json", "results/240/protocol.json", "results/240/runs.jsonl",
             "results/240/tasks.csv", "results/239/tasks.csv", "research/cube240/run.py",
             *(f"src/boostpaths/hinge_paths/{k}.py" for k in ("__init__", "model", "kernel", "pack")))
    return dict(order=ref.order(), shift=list(shift.panel.TASKS), cap=768, modes=list(MODES),
                controls=list(CONTROLS), positions=SLOTS, cohorts=cohorts(),
                pairing={k: list(v) for k, v in PAIRING.items()},
                recipes={k: list(v) for k, v in RECIPES.items()},
                pairs=list(map(list, PAIRS)), files={p: source.hash_file(p) for p in files})


def fit(job):
    t, s, o = job
    data, meta, reduced, identity, seeds = prev.inputs(job)
    x, y, _, _, tr, val, groups = reduced
    ti, vi = CompactBoostSix(random_state=s)._split(y, val)
    bank = Fitter(x, y, ti, vi, s, 768)
    specs = prior.SCALED
    paths, context, start = shared_paths(bank, specs)
    if not getattr(fit, "warmed", False):
        rng = np.random.default_rng(241)
        mx = rng.normal(size=(256,12))
        my = (mx[:,0]*mx[:,1] > 0.).astype(int)
        warm = Fitter(mx, my, np.arange(202), np.arange(202,256), 241, 3)
        for name in ("route", "axis", "shrink", "replica", "free", "hinge"):
            make_path(warm, specs, name)
        fit.warmed = True
    with (prev.OUT/"runs.jsonl").open("rb") as fp:
        a = next(r for r in map(json.loads, fp) if (r["task"], r["seed"]) == (t,s))
    records, traces, cpu, pieces = {}, {}, {}, {}
    for name in ("route", "axis", "shrink", *RECIPES):
        before = process_time_ns()
        pieces[name] = make_path(bank, specs, name)
        cpu[name] = (process_time_ns()-before)/1e9
    for mode in MODES:
        model = HingePathBoost(random_state=s, mode=mode)
        model._finish(bank, paths, groups, np.array([0,1]), specs, pieces, copy=True)
        model.start_, model.context_ = start, context
        stats = dict(**identity, **prior.lock.base.info(model), path_losses=model.validation_loss_.tolist(),
                     gates=model.pruning_stats_.tolist(), cutoff=model.threshold_, slack=model.slack_,
                     drift=model.mean_drift_, shift=model.rms_shift_, aligned=model.aligned_counts_.tolist())
        snapshot = CompiledAligned().capture(model)
        record = prior.lock.base.record(data, meta, seeds, (t,s,mode), snapshot, stats, 0.)
        for k in ("cpu", "predict", "explain"):
            record.pop(k)
        if mode in ("axis", "lattice"):
            if (json.loads(source.encode(record)) != a["records"][mode] or
                    json.loads(source.encode(model.refinement_)) != a["traces"][mode]):
                raise ValueError((job, mode, "historical replica mismatch"))
        records[mode], traces[mode] = record, model.refinement_
    return json.loads(source.encode(dict(task=t, seed=s, records=records, traces=traces, cpu=cpu)))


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
