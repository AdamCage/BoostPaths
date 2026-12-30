"""223. Re-evaluate the exact selection rule on both previously opened panels."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import pandas as pd

from boostpaths.switch_paths.model import SwitchRouteBoost, challenge, Fitter, CompactBoostSix
from boostpaths.fast_routes import CompiledAligned
from research.switch222 import run as synthetic
from research.transfer218 import run as transfer

OUT = Path("results/223")
source,prior = transfer.source,transfer.prior
FIELDS = ("task","model","logloss","auc","brier","fraction90","top3","mask_win")


def signature():
    if synthetic.signature()!=json.loads((synthetic.OUT/"protocol.json").read_bytes()):
        raise ValueError("222 freeze changed")
    files = ("research/reuse223/plan.md","research/reuse223/run.py","results/222/protocol.json",
             "results/212/tasks.csv","results/212/runs.jsonl","results/218/tasks.csv","results/218/runs.jsonl")
    return dict(order=order(),step=5,files={f:source.hash_file(f) for f in files})


def order():
    return dict(develop=list(dict.fromkeys(t for t,s,o in prior.jobs())),
                transfer=json.loads((transfer.panel.OUT/"protocol.json").read_bytes())["order"])


def jobs():
    return [*prior.jobs(),*((t,s,None) for t,s,m in transfer.jobs() if m=="scaled")]


@lru_cache(maxsize=1)
def original():
    result = {}
    for v in map(json.loads,(prior.OUT/"runs.jsonl").read_bytes().splitlines()):
        r = v["records"]["scaled"]
        result[r["task"],r["seed"]] = dict(**r,**v["cpu"]["scaled"])
    for r in map(json.loads,(transfer.OUT/"runs.jsonl").read_bytes().splitlines()):
        if r["model"]=="scaled":
            result[r["task"],r["seed"]] = r
    return result


def fit(job):
    t,s,o = job
    if o is None:
        data,meta = transfer.panel.load(t)
        reduced,identity = transfer.bench.design(data,t,s)
        seeds = transfer.panel.seal.SEEDS
    else:
        data,meta,reduced,ix,seeds = prior.prior.inputs(t,s,o)
        identity = dict(training_hash=source.digest(ix,*reduced[4:6]),retained=len(ix))
    x,y,_,_,tr,val,groups = reduced
    initial = original()[t,s]
    for k in ("data_hash","split_hash","design_hash","groups_hash","training_hash","retained"):
        if initial[k]!={**meta,**identity}[k]:
            raise ValueError((job,"input",k))
    ti,vi = CompactBoostSix(random_state=s)._split(y,val)
    bank = Fitter(x,y,ti,vi,s,768)
    candidate,info = challenge(bank,groups,"switch",.01)
    selected = candidate is not None and info["loss"]+1./len(vi)<min(initial["path_losses"])
    panel = "transfer" if o is None else "develop"
    full = bool(selected or order()[panel].index(t)%5==0)
    info["selected"] = selected
    record = None
    if full:
        model = SwitchRouteBoost(random_state=s).fit(x,y,validation_indices=val,groups=groups)
        if info!=model.switch_ or model.original_loss_.tolist()!=initial["path_losses"]:
            raise ValueError((job,"selection disagreement"))
        stats = dict(**identity,**prior.lock.base.info(model),path_losses=model.validation_loss_.tolist(),
                     gates=model.pruning_stats_.tolist(),cutoff=model.threshold_,slack=model.slack_,
                     drift=model.mean_drift_,shift=model.rms_shift_,aligned=model.aligned_counts_.tolist())
        snapshot = CompiledAligned().capture(model)
        record = prior.lock.base.record(data,meta,seeds,(t,s,"switch"),snapshot,stats,0.)
        for k in ("cpu","predict","explain"):
            record.pop(k)
        if not selected and any(record[k]!=initial[k] for k in ("pred_hash","rounds","weights","curves_hash")):
            raise ValueError((job,"changed fallback"))
    return dict(task=t,seed=s,panel=panel,training_hash=identity["training_hash"],
                info=info,full=full,record=record)


def tables(rows):
    groups,stats = {},[]
    for (t,s,o),v in zip(jobs(),rows,strict=True):
        if (t,s)!=(v["task"],v["seed"]):
            raise ValueError("223 order")
        base = original()[t,s]
        r = v["record"] if v["full"] else base
        info = v["info"]
        groups.setdefault(t,[]).append(dict(r,model="switch",cpu=0.,explain=dict(seconds=0.),predict=0.))
        stats.append(dict(task=t,seed=s,panel=v["panel"],proposed=int(info["proposal"] is not None),
                          passed=int(info["passed"]),selected=int(info["selected"]),full=int(v["full"]),
                          delta=r["logloss"]-base["logloss"]))
    a,b = pd.read_csv(prior.OUT/"tasks.csv"),pd.read_csv(transfer.OUT/"tasks.csv")
    df = pd.concat([a,b[b.phase=="fixed"]],ignore_index=True)
    view = df[df.model.isin(["scaled",*prior.LIBS])][list(FIELDS)]
    add = pd.DataFrame([prior.lock.base.combine(pair) for pair in groups.values()])[list(FIELDS)]
    frame = pd.concat([view,add],ignore_index=True)
    frame["panel"] = frame.task.map({t:k for k,seq in order().items() for t in seq})
    means = []
    for p in ("develop","transfer","all"):
        block = frame if p=="all" else frame[frame.panel==p]
        means.append(block.groupby("model",as_index=False).mean(numeric_only=True).assign(panel=p))
    return dict(checks=pd.DataFrame(stats),tasks=frame,means=pd.concat(means,ignore_index=True))


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
