"""194. First prospective panel of the method registered in 193."""
from importlib import import_module
import json
from pathlib import Path

from research.lock193 import run as lock
import numpy as np


OUT = Path("results/194")
CACHE = Path("outputs/wide194/prepared")
suite, source = lock.suite, lock.source


def prepare(module, t):
    x, y, test, yt, tr, val, groups = module.load(t)
    perm = np.random.default_rng(194031).permutation(len(yt))
    data = tuple(map(np.ascontiguousarray, (x, y, test[perm], yt[perm], np.sort(tr), np.sort(val), groups)))
    meta = suite.metadata(t, data)
    if not (8 <= meta["groups"] <= 32 and meta["features"] <= 96 and 1800 <= len(y)+len(yt) <= 40000):
        raise ValueError(f"{t} is outside the planned range")
    ids = np.unique(np.vstack((x, test)), axis=0, return_inverse=True)[1].reshape(-1)
    if np.isin(ids[tr], ids[val]).any() or np.isin(ids[:len(x)], ids[len(x):]).any():
        raise ValueError(f"{t} crosses split boundaries")
    training = {}
    for seed in lock.SEEDS:
        reduced, keep = lock.old.drop.perturb(data, t, seed)
        if any(len(np.unique(reduced[1][idx])) != 2 for idx in reduced[4:6]):
            raise ValueError(f"{t} loses a class")
        training[str(seed)] = dict(training_hash=source.digest(keep, *reduced[4:6]), retained=len(keep))
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(CACHE/f"{t}.npz", *data)
    return meta, training


def signature():
    method = lock.verify()
    tasks, meta, train, panels = [], {}, {}, {}
    for group in lock.PANELS:
        module = import_module("research.wide194."+group)
        panels[group] = list(module.TASKS)
        for t in module.TASKS:
            if t in tasks or not t.replace("_","").replace("-","").isalnum():
                raise ValueError("Invalid task identity")
            tasks.append(t)
            meta[t], train[t] = prepare(module, t)
    files = ("results/193/protocol.json", *(f"research/wide194/{group}{suffix}"
             for group in lock.PANELS for suffix in (".py", ".md", "_plan.md")))
    return dict(order=sorted(tasks, key=lambda k: -meta[k]["n_train"]*meta[k]["features"]),
                data=meta, train=train, panels=dict(all=tasks, **panels), seeds=method["seeds"],
                models=method["models"], primary=method["primary"], files={f: source.hash_file(f) for f in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s, m) for i, t in enumerate(panel["order"]) for s in lock.SEEDS
            for m in (lock.MODELS if i%2 == 0 else lock.MODELS[::-1])]


def load(task):
    with np.load(CACHE/f"{task}.npz", allow_pickle=False) as archive:
        data = tuple(archive[f"arr_{i}"] for i in range(7))
    meta = json.loads((OUT/"protocol.json").read_bytes())["data"][task]
    if suite.metadata(task, data) != meta:
        raise ValueError("Changed cache")
    return data, meta


def fit(job):
    t, s, m = job
    data, meta = load(t)
    r = lock.measure(job, data, meta)
    lock.check(job, r, meta)
    if suite.metadata(t, data) != meta:
        raise ValueError("Changed input")
    return r


def tables(rows):
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    records = {}
    for key, r in zip(jobs(), rows, strict=True):
        t, seed, name = key
        lock.check(key, r, {**cfg["data"][t], **cfg["train"][t][str(seed)]})
        records[key] = r
    return lock.tables(records, cfg)


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
