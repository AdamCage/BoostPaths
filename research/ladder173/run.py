"""173. Separate the effects of lower learning rates, fewer leaves, and local maps."""
import json
from pathlib import Path
import time

from research.horizon172 import run as prior
from boostpaths.ladder_fork import LadderForkBoost, settings
import pandas as pd
import numpy as np


source, suite, base, old = prior.source, prior.suite, prior.base, prior.old
OUT = Path("results/173")
ARMS = ("rate", "ladder", "local")
ALL = (*ARMS, *prior.MODELS)


def signature():
    cfg = prior.signature()
    if cfg != json.loads((prior.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed inputs")
    files = ("research/ladder173/plan.md", "research/ladder173/run.py", "src/boostpaths/ladder_fork.py",
             "results/172/protocol.json", "results/172/runs.jsonl")
    return dict(order=cfg["order"], seeds=cfg["seeds"], cap=cfg["cap"],
                paths={m: json.loads(json.dumps(settings(m))) for m in ARMS},
                files={p: source.hash_file(p) for p in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s, m) for t in panel["order"] for s in suite.SEEDS for m in ARMS]


def fit(job):
    task, seed, name = job
    data, meta = suite.load(task)
    base.warm()
    start = time.process_time()
    m = LadderForkBoost(profile=name, random_state=seed).fit(data[0], data[1], validation_indices=data[5])
    cpu = time.process_time()-start
    stats = dict(**base.info(m), path_losses=m.validation_loss_.tolist())
    return base.record(data, meta, suite.SEEDS, job, m, stats, cpu, base.structure(m))


def tables(rows):
    cfg = json.loads((suite.OUT/"protocol.json").read_bytes())
    by_key = {(r["task"], r["seed"], r["model"]): r
              for r in map(json.loads, (prior.OUT/"runs.jsonl").read_bytes().splitlines())}
    for key, r in zip(jobs(), rows, strict=True):
        t, seed, name = key
        meta = cfg["data"][t]
        old.check_record(dict(r, geometry=None), key, meta, prior.CAP)
        ref = by_key[t, seed, "surface"]
        if (old.bincheck(r["attribution"], meta, "grid")
                or not np.array_equal(suite.entropy_weights(r["path_losses"], cfg["slack"]), r["weights"])
                or any(r[k][i] != ref[k][i] for i in (0, 1, 5) for k in ("path_losses", "evaluated", "rounds"))):
            raise ValueError("Changed training paths or attributions")
        by_key[key] = r
    points = []
    for t in suite.REAL:
        for name in ALL:
            pair = [by_key[t, s, name] for s in suite.SEEDS]
            current = base.combine(pair)
            current.update(middle_weight=np.mean([sum(r["weights"][2:5]) for r in pair]),
                           selected=np.mean([n for r in pair for n in r["rounds"]]))
            points.append(current)
    tasks = pd.DataFrame(points)
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    means = tasks.groupby("model", as_index=False).mean(numeric_only=True)
    rivals = [(a, b) for a in ARMS for b in ("surface", "entropy", *suite.match.LIBS)]
    rivals.extend([("ladder", "rate"), ("local", "ladder")])
    effects = base.effects(tasks, "real", rivals)
    return dict(tasks=tasks, means=means, effects=pd.DataFrame(effects))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
