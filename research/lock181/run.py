"""Prespecify the estimators, budgets and paired evaluation before inspecting 182."""
from functools import lru_cache
import json
from pathlib import Path
import time
from unittest.mock import patch

from research.shrink179 import run as tune
from research.medium178 import repair as medium
from research.anchor175 import run as drop
from boostpaths.mixed_subtree import MixedSubtreeBoost, schedule_for, PROFILES
from boostpaths.regularized_subtree import tuning
import numpy as np
import pandas as pd

suite = medium.p.suite
source, base, old = suite.source, suite.base, suite.old
OUT = Path("results/181")
SEEDS = (182011, 182014)
LIBS = suite.match.LIBS
OURS = ("adaptive", "plain")
MODELS = (*OURS, *LIBS)
CAP = 768
PANELS = ("us", "world", "nature")


def signature():
    if (tune.signature() != json.loads((tune.OUT/"protocol.json").read_bytes()) or
            medium.verified() != json.loads((medium.p.OUT/"protocol.json").read_bytes())):
        raise ValueError("Changed development protocol")
    files = ("research/lock181/run.py", "research/lock181/plan.md", "research/field182/plan.md",
             "research/field182/run.py", "research/anchor175/run.py", "research/suite169/run.py",
             "research/holdout100/bench.py", "research/hybrid071/baselines.py",
             "research/external101/run.py", "research/external161/run.py", "research/matched164/run.py",
             "research/routes167/run.py", "results/177/validation.json", "results/178/validation.json",
             "results/179/protocol.json", "results/180/protocol.json", "env/regularization/uv.lock",
             *(f"results/{i}/means.csv" for i in range(177,181)),
             *(f"src/boostpaths/{f}.py" for f in ("subtree", "subtree_kernel", "mixed_subtree",
                 "regularized_subtree", "stable_duo", "consensus_fork", "ladder_fork", "fork_table",
                 "fork_kernel", "pathcontrast", "contrast_kernel", "compact_six", "partition_table")))
    return dict(models=list(MODELS), primary=MODELS[0], seeds=list(SEEDS), panels=list(PANELS),
                cap=CAP, catboost_leaf_steps=10, patience=50, slack=suite.controls.SLACK,
                params={k: MixedSubtreeBoost(schedule=k).get_params() for k in OURS},
                paths={k: list(v) for k,v in PROFILES.items()}, env=old.bench.previous.environment(),
                files={p: source.hash_file(p) for p in files})


def verify():
    cfg = signature()
    if cfg != json.loads((OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed method")
    return cfg


@lru_cache(maxsize=None)
def warm(name):
    if name in LIBS:
        old.warm(name)
    else:
        rng = np.random.default_rng(181)
        x = rng.normal(size=(300, 6))
        m = MixedSubtreeBoost(schedule=name, n_estimators=2).fit(x, np.arange(len(x))%2)
        m.decision_function(x[:5])
        m.explain(x[:5])


def library(name, seed, data, slack):
    backend = old.bench.baselines
    train = backend._train
    stages = []

    def fixed(lib, settings, x, y, rounds, valid=None):
        if lib == "catboost":
            settings = dict(settings, leaf_estimation_iterations=10)
        model, curve = train(lib, settings, x, y, rounds, valid)
        if lib == "catboost":
            actual = model.get_all_params()
            if actual["leaf_estimation_iterations"] != 10 or actual["leaf_estimation_method"] != "Newton":
                raise ValueError("Unexpected leaf parameters")
            stages.append("search" if valid is not None else "refit")
        return model, curve

    with patch.object(backend, "_train", fixed):
        model, stats = suite.train(name, seed, data, CAP)
    model.weights = suite.entropy_weights(stats["path_losses"], slack)
    stats.update(weights=model.weights.tolist(), stages=stages)
    return model, stats


def measure(job, data, meta, seeds=SEEDS, perturb=True):
    t, seed, name = job
    reduced, ix = drop.perturb(data, t, seed) if perturb else (data, np.arange(len(data[0])))
    x, y, _, _, tr, val, g = reduced
    slack, cutoff = tuning(len(x), len(val), suite.controls.SLACK, 1.5, .65)
    warm(name)
    start = time.process_time()
    if name in LIBS:
        m, stats = library(name, seed, reduced, slack)
    elif name in OURS:
        m = MixedSubtreeBoost(random_state=seed, schedule=name).fit(x, y, validation_indices=val, groups=g)
        stats = dict(**base.info(m), path_losses=m.validation_loss_.tolist(), gates=m.pruning_stats_.tolist(),
                     cutoff=m.threshold_, drift=m.mean_drift_, schedule=m.schedule_, shift=m.rms_shift_)
    else:
        raise ValueError(name)
    cpu = time.process_time()-start
    stats.update(retained=len(x), training_hash=source.digest(ix, tr, val), slack=slack)
    if name in OURS:
        stats["structure"] = base.structure(m)
    return base.record(data, meta, seeds, job, m, stats, cpu)


def check(key, r, meta):
    t, s, m = key
    old.check_record(r, key, meta, CAP)
    slack, cutoff = tuning(r["retained"], r["n_valid"], suite.controls.SLACK, 1.5, .65)
    if r["slack"] != slack or not np.array_equal(suite.entropy_weights(r["path_losses"], slack), r["weights"]):
        raise ValueError("Invalid entropy solution")
    if m in OURS:
        tune.p.check(key, r, meta)
        if (r["schedule"] != schedule_for(m, r["retained"]) or abs(r["drift"]) > 1e-10
                or r["cutoff"] != cutoff or any(not 0 <= v["continued"] <= v["joint"] <= n
                for n, v in zip(r["rounds"], r["structure"]["paths"], strict=True))):
            raise ValueError("Invalid projection or tree")
    elif m == "catboost" and sorted(r["stages"]) != ["refit"]*6+["search"]*6:
        raise ValueError("CatBoost configuration")


def points(records, order, seeds=SEEDS):
    estimates = []
    for t in order:
        for seed in seeds:
            if len({records[t, seed, m]["training_hash"] for m in MODELS}) != 1:
                raise ValueError("Mismatched fits")
        for m in MODELS:
            pair = [records[t, seed, m] for seed in seeds]
            v = base.combine(pair)
            v.update(retained=np.mean([r["retained"] for r in pair]),
                     predict=np.mean([r["predict"] for r in pair]),
                     explain=np.mean([r["explain"]["seconds"] for r in pair]))
            if m in OURS:
                for k in ("continued", "joint", "uses_two"):
                    v[k] = np.mean([r["structure"][k] for r in pair])
            estimates.append(v)
    tasks = pd.DataFrame(estimates)
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    return tasks


def tables(tasks, panels):
    reports, effects, sensitivity = [], [], []
    for tag, names in panels.items():
        view = tasks[tasks.task.isin(names)]
        reports.append(view.groupby("model", as_index=False).mean(numeric_only=True).assign(panel=tag))
        effects.extend(base.effects(view, tag, [(MODELS[0], k) for k in MODELS[1:]]))
        wide = view.pivot(index="task", columns="model", values="logloss")
        for rival in MODELS[1:]:
            d = wide[MODELS[0]]-wide[rival]
            loo = (d.sum()-d)/(len(d)-1)
            sensitivity.append(dict(panel=tag, rival=rival, median=d.median(), min_loo=loo.min(),
                                    max_loo=loo.max(), most_favorable_to_us=loo.idxmax(),
                                    most_unfavorable_to_us=loo.idxmin()))
    return dict(tasks=tasks, means=pd.concat(reports, ignore_index=True), effects=pd.DataFrame(effects),
                sensitivity=pd.DataFrame(sensitivity))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT/"protocol.json").exists():
        blob = source.encode(signature())
        with (OUT/"protocol.json").open("xb") as f:
            f.write(blob)
    print("Verified", len(verify()["files"]), "inputs")
