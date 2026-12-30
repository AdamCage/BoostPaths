"""172. Check sensitivity of six methods to raising the common iteration cap."""
from pathlib import Path
import json
import time

from research.suite169 import run as suite
from boostpaths.stable_duo import entropy_weights
import numpy as np
import pandas as pd


source, base, old = suite.source, suite.base, suite.old
OUT = Path("results/172")
CAP = 768
OURS = ("calibrated", "surface", "entropy")
MODELS = (*OURS, *suite.match.LIBS)


def signature():
    cfg = json.loads((suite.OUT/"protocol.json").read_bytes())
    for name, digest in cfg["files"].items():
        if source.hash_file(name) != digest:
            raise ValueError(f"Changed input {name}")
    files = ("research/horizon172/plan.md", "research/horizon172/run.py", "results/169/protocol.json",
             "results/169/runs.jsonl", "research/suite169/run.py")
    return dict(order=[t for t in cfg["order"] if t in suite.REAL], seeds=list(suite.SEEDS),
                methods=list(MODELS), cap=CAP, env=old.bench.previous.environment(),
                files={p: source.hash_file(p) for p in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s, m) for i, t in enumerate(panel["order"]) for s in suite.SEEDS
            for m in (MODELS if i % 2 == 0 else MODELS[::-1])]


def fit(job):
    task, seed, name = job
    data, meta = suite.load(task)
    if name in suite.match.LIBS or name == "entropy":
        old.warm(name if name in suite.match.LIBS else "grid")
    else:
        base.warm()
    start = time.process_time()
    m, stats = suite.train(name, seed, data, CAP)
    cpu = time.process_time()-start
    return base.record(data, meta, suite.SEEDS, job, m, stats, cpu)


def tables(rows):
    cfg = json.loads((suite.OUT/"protocol.json").read_bytes())
    original = suite.checked(list(map(json.loads, (suite.OUT/"runs.jsonl").read_bytes().splitlines())))
    by_key = {}
    for key, r in zip(jobs(), rows, strict=True):
        t, seed, name = key
        meta = cfg["data"][t]
        old.check_record(r, key, meta, CAP)
        if (name in OURS and old.bincheck(r["attribution"], meta, "grid")
                or not np.array_equal(entropy_weights(r["path_losses"], cfg["slack"]), r["weights"])):
            raise ValueError("Invalid run")
        by_key[key] = r
    points = []
    for t in suite.REAL:
        for name in MODELS:
            pair = [by_key[t, s, name] for s in suite.SEEDS]
            current = base.combine(pair)
            prev = base.combine([original[t, s, name] for s in suite.SEEDS])
            current.update(change=current["logloss"]-prev["logloss"],
                           at_cap=sum(n == CAP for r in pair for n in r["evaluated"]),
                           selected=np.mean([n for r in pair for n in r["rounds"]]))
            points.append(current)
    tasks = pd.DataFrame(points)
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    means = tasks.groupby("model", as_index=False).mean(numeric_only=True)
    rivals = [(a, b) for a in OURS for b in suite.match.LIBS]
    effects = base.effects(tasks, "real", rivals)
    wide = tasks.pivot(index="task", columns="model", values="logloss")
    robustness = []
    for a, b in rivals:
        d = wide[a]-wide[b]
        loo = (d.sum()-d)/(len(d)-1)
        robustness.append(dict(model=a, rival=b, median=d.median(), min_loo=loo.min(), max_loo=loo.max(),
                               most_favorable_to_us=loo.idxmax(), most_unfavorable_to_us=loo.idxmin()))
    return dict(tasks=tasks, means=means, effects=pd.DataFrame(effects), sensitivity=pd.DataFrame(robustness))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
