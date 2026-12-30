"""168. Compare terminal projection based on amplitude and path disagreement."""
from copy import deepcopy
import json
from pathlib import Path
import time

from research.routes167 import run as base
from boostpaths.consensus_fork import ForkTableBoost, _project
import numpy as np
import pandas as pd

OUT = Path("results/168")
source, old = base.source, base.old
ARMS = {"consensus": (1., 0.), "amplitude": (0., .65), "both": (1., .65)}


def signature():
    cfg = base.signature()
    if cfg != json.loads((base.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed inputs")
    files = ("research/consensus168/run.py", "research/consensus168/plan.md",
             "src/boostpaths/consensus_fork.py", "results/167/protocol.json", "results/167/runs.jsonl")
    return dict(order=cfg["order"], seeds=cfg["seeds"], params=cfg["params"],
                arms={k: list(v) for k, v in ARMS.items()}, files={p: source.hash_file(p) for p in files})


def prior():
    return {(r["task"], r["seed"]): r for r in map(json.loads, (base.OUT/"runs.jsonl").read_bytes().splitlines())
            if r["model"] == "surface"}


def jobs():
    return list(prior())


def diagnostics(m):
    return dict(retention=m.field_retention_.tolist(), signal=m.field_energy_.tolist(),
                scatter=m.field_scatter_.tolist(), drift=m.mean_drift_, rms=m.rms_shift_)


def fit(job):
    task, seed = job
    ref = prior()[job]
    if (old.CACHE/f"{task}.npz").exists():
        with np.load(old.CACHE/f"{task}.npz", allow_pickle=False) as archive:
            data = tuple(archive[f"arr_{i}"] for i in range(7))
    else:
        data = base.prev.load(task)
    meta = old.metadata(task, data)
    x, y, test, yt, tr, val, groups = data
    base.warm()
    m = ForkTableBoost(random_state=seed).fit(x, y, validation_indices=val)
    digest = source.digest(m.decision_function(test))
    if (any(ref[k] != v for k, v in {**meta, **base.info(m)}.items())
            or ref["attribution"]["raw_hash"] != digest):
        raise ValueError("Changed original fits")
    costs, result = {}, {}
    for model, (strength, threshold) in ARMS.items():
        b = deepcopy(m)
        start = time.process_time()
        _project(b, x, groups, strength, threshold)
        costs[model] = time.process_time()-start
        row = base.record(data, meta, old.SEEDS, (*job, model), b, base.info(b), 0.)
        result[model] = {**diagnostics(b), **{k: row[k] for k in (*old.SCORES, "pred_hash", "attribution")}}
    return dict(task=task, seed=seed, original=digest, cpu=costs, updated=result)


def tables(rows):
    past = prior()
    order = json.loads((OUT/"protocol.json").read_bytes())["order"]
    records = {}
    stats = []
    for key, r in zip(jobs(), rows, strict=True):
        task, seed = key
        p = past[key]
        if (key != (r["task"], r["seed"]) or p["attribution"]["raw_hash"] != r["original"]
                or set(r["updated"]) != set(ARMS)):
            raise ValueError("Invalid input row")
        records[task, seed, "surface"] = p
        for model, update in r["updated"].items():
            if (not 0 <= min(update["retention"]) <= max(update["retention"]) <= 1
                    or abs(update["drift"]) > 1e-10 or old.bincheck(update["attribution"], p, "grid")):
                raise ValueError("Invalid projection")
            records[task, seed, model] = {**p, **update, "model": model, "cpu": p["cpu"]+r["cpu"][model]}
            stats.append(dict(task=task, seed=seed, model=model, retained=np.mean(update["retention"]),
                              drift=update["drift"], rms=update["rms"], extra_cpu=r["cpu"][model]))
    tasks = pd.DataFrame([base.combine([records[t, s, m] for s in old.SEEDS]) for t in order
                          for m in ("surface", *ARMS)])
    tasks["utility"] = tasks.top3+tasks.mask_win-tasks.fraction90
    means = tasks.groupby("model", as_index=False).mean(numeric_only=True)
    ref = means.loc[means.model == "surface"].iloc[0]
    means["admissible"] = means.logloss <= ref.logloss+.0005
    best = means.loc[means.admissible].sort_values("utility", ascending=False).iloc[0]
    means["selected"] = means.model == (best.model if best.utility > ref.utility else "surface")
    return dict(tasks=tasks, means=means, projections=pd.DataFrame(stats),
                effects=pd.DataFrame(base.effects(tasks, "all", [(m, "surface") for m in ARMS])))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
