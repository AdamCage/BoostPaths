"""Deterministic stage archives and paired, whole-history resampling."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from . import early_core as ec, temporal_core as c


def parallel(f, jobs, count):
    if count < 1:
        raise ValueError("Invalid process count")
    start = perf_counter()
    ordered = [None]*len(jobs)
    with ProcessPoolExecutor(max_workers=count) as pool:
        indices = {pool.submit(f, job): i for i, job in enumerate(jobs)}
        for n, result in enumerate(as_completed(indices), 1):
            ordered[indices[result]] = result.result()
            if n % 12 == 0 or n == len(jobs):
                print(n, "/", len(jobs), round(perf_counter()-start, 1), "seconds", flush=True)
    return ordered


def history_keys():
    path = Path("results/043")
    config = json.loads((path/"pilot.json").read_bytes())
    if ec.pilot_rule(c.table(path/"pilot.csv")) != config:
        raise ValueError("Pilot mismatch")
    return [(w, i) for w in ec.WORLDS for i in range(config["reps"])]


def inputs(stage, modules, extras=()):
    paths = ["env/regularization/uv.lock", "research/early-plan.md",
             f"research/protocols/{stage:03}.md", *extras]
    shared = ("early_core", "temporal_core", "temporal_metrics", "early_archive")
    paths += [f"src/boostpaths/{m}.py" for m in (*shared, *modules)]
    return {f: c.digest(f, f.endswith((".gz", ".csv", ".json"))) for f in paths}


def write_or_check(path, data, write):
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if path.read_bytes() != data:
        raise ValueError(f"Different content in {path}")


def tables(folder, batches, names, write):
    for i, name in enumerate(names):
        rows = [r for batch in batches for r in batch[i]]
        data = c.packed(rows) if name.endswith(".gz") else c.csv_bytes(rows)
        write_or_check(folder/name, data, write)


def manifest(stage, folder, snapshot, names, write):
    packages = ("lightgbm", "numpy", "scipy", "scikit-learn")
    info = dict(stage=stage, python=platform.python_version(),
                packages={p:version(p) for p in packages}, inputs=snapshot,
                files={k:c.digest(folder/k, True) for k in names})
    write_or_check(folder/"manifest.json", c.encode(info), write)


def bootstrap(stage):
    n = len(history_keys())//len(ec.WORLDS)
    rng = np.random.default_rng(stage*1000+1)
    ids = rng.integers(n, size=(20000, len(ec.WORLDS), n)) + (np.arange(3)*n)[None,:,None]
    return ids.reshape(20000, -1)


def paired(d, ids, m=1, threshold=0.):
    d = np.asarray(d, float)
    if d.shape != (ids.shape[1],) or not np.isfinite(d).all():
        raise ValueError("Missing or repeated histories")
    means = d[ids].mean(axis=1)
    lower, low, high, upper = np.quantile(means, [.05/m, .025, .975, 1-.05/m])
    return dict(mean=d.mean(), low=low, high=high, lower=lower, upper=upper,
                threshold=threshold, passed=bool(upper < threshold),
                positive=int(np.sum(d>0)), negative=int(np.sum(d<0)))
