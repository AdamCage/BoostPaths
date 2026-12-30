"""183. Identical estimators on three outer splits of each historical small source."""
from functools import lru_cache
import json
from pathlib import Path

from research.lock181 import run as lock
import pandas as pd

p = lock.tune.p
source, exp = p.source, p.exp
OUT = Path("results/183")


def signature():
    cfg = lock.verify()
    files = ("research/transfer183/run.py", "research/transfer183/plan.md",
             "results/181/protocol.json", "results/143/protocol.json")
    return dict(order=p.signature()["order"], models=cfg["models"], outers=list(exp.OUTERS),
                files={f: source.hash_file(f) for f in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s, m, o) for t in panel["order"] for o in exp.OUTERS for s in exp.slots(o) for m in lock.MODELS]


@lru_cache(maxsize=3)
def prepare(t, outer):
    cfg = p.prev.registration()
    meta, data, _ = exp.prepare(t, outer, t in cfg["categorical_tasks"])
    if meta != cfg["splits"][t][str(outer)]:
        raise ValueError("Changed original sources")
    return data


def info(meta, seed):
    info = {k: meta[k] for k in exp.SHARED if k != "task"}
    n, v = meta["counts"][str(seed)]
    return dict(**info, split_hash=meta["splits"][str(seed)], n_inner=n, n_valid=v)


def fit(job):
    t, s, m, o = job
    x, y, test, yt, g, splits = prepare(t, o)
    data = x, y, test, yt, *splits[s], g
    meta = info(p.prev.registration()["splits"][t][str(o)], s)
    r = lock.measure(job[:3], data, meta, exp.slots(o), perturb=False)
    lock.check(job[:3], r, meta)
    return r


def tables(rows):
    cfg = p.prev.registration()
    order = json.loads((OUT/"protocol.json").read_bytes())["order"]
    records = {o: {} for o in exp.OUTERS}
    for key, r in zip(jobs(), rows, strict=True):
        t, seed, name, outer = key
        meta = info(cfg["splits"][t][str(outer)], seed)
        lock.check(key[:3], r, meta)
        if r["retained"] != r["n_train"]:
            raise ValueError("Unexpected subsetting")
        records[outer][key[:3]] = r
    splits = pd.concat([lock.points(rr, order, exp.slots(o)).assign(outer=o)
                        for o, rr in records.items()], ignore_index=True)
    tasks = splits.drop(columns=["outer", "rank"]).groupby(["model","task"], as_index=False).mean(numeric_only=True)
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    return dict(**lock.tables(tasks, dict(all=order)), splits=splits)


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
