"""177. Average admissible prunings in a fixed six-path development protocol."""
from functools import lru_cache
import json
from pathlib import Path
import time

from research.transfer176 import run as prev
from boostpaths.subtree import SubtreeBoost
import numpy as np
import pandas as pd

base, source, exp = prev.base, prev.source, prev.experiment
OUT = Path("results/177")
OUTER = exp.OUTERS[0]
SEEDS = exp.slots(OUTER)
ARMS = {"plain": {"pruning": "none"}, "local": {"pruning": "local"}, "nested": {}, "half": {"power": .5}}
COMPARISONS = (("nested", "plain"), ("nested", "local"), ("half", "nested"), ("half", "plain"))
FILES = ("src/boostpaths/subtree.py", "src/boostpaths/subtree_kernel.py", "src/boostpaths/fork_table.py",
         "src/boostpaths/fork_kernel.py", "src/boostpaths/ladder_fork.py", "research/transfer176/run.py",
         "research/routes167/run.py", "research/joint115/run.py", "research/external101/run.py",
         "src/boostpaths/compiled_fork.py", "results/176/manifest.json", "env/regularization/uv.lock")


def signature():
    cfg = prev.signature()
    if cfg != json.loads((prev.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed original sources")
    files = (*FILES, "research/subtree177/plan.md", "research/subtree177/run.py",
             "results/176/protocol.json", "results/176/runs.jsonl")
    return dict(order=cfg["order"], seeds=list(SEEDS), outer=OUTER, env=exp.environment(),
                methods={k: SubtreeBoost(**v).get_params() for k, v in ARMS.items()},
                files={p: source.hash_file(p) for p in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s, m) for t in panel["order"] for s in SEEDS for m in ARMS]


@lru_cache(maxsize=3)
def prepare(t):
    cfg = prev.registration()
    meta, data, _ = exp.prepare(t, OUTER, t in cfg["categorical_tasks"])
    if meta != cfg["splits"][t][str(OUTER)]:
        raise ValueError("Changed data")
    return meta, data


def inputs(t, seed):
    meta, (x, y, test, yt, g, splits) = prepare(t)
    tr, val = splits[seed]
    info = {k: meta[k] for k in exp.SHARED if k != "task"}
    info.update(split_hash=exp.digest(tr, val), n_inner=len(tr), n_valid=len(val))
    return (x, y, test, yt, tr, val, g), info


@lru_cache(maxsize=None)
def warm():
    x = np.random.default_rng(177).normal(size=(250, 7))
    m = SubtreeBoost(n_estimators=2).fit(x, np.arange(len(x)) % 2)
    m.explain(x[:4])
    m.decision_function(x[:4])


def measure(job, data, meta, seeds, method):
    task, seed, name = job
    warm()
    start = time.process_time()
    m = method.fit(data[0], data[1], validation_indices=data[5])
    cpu = time.process_time()-start
    stats = dict(**base.info(m), path_losses=m.validation_loss_.tolist(), gates=m.pruning_stats_.tolist())
    return base.record(data, meta, seeds, job, m, stats, cpu)


def fit(job):
    t, s, m = job
    data, meta = inputs(t, s)
    return measure(job, data, meta, SEEDS, SubtreeBoost(random_state=s, **ARMS[m]))


def check(key, r, meta):
    base.old.check_record(r, key, meta, 768)
    if base.old.bincheck(r["attribution"], meta, "grid"):
        raise ValueError("Invalid grouped explanation")
    if len(r["gates"]) != 6 or any(not 0 <= v[1] <= v[0]+1e-8 or not 0 <= v[2] <= v[0]
                                  for v in r["gates"]):
        raise ValueError("Invalid active gates")


def score(pair):
    point = base.combine(pair)
    gates = np.sum([v for r in pair for v in r["gates"]], axis=0)
    point.update(retention=gates[1]/gates[0] if gates[0] else np.nan,
                 suppressed=gates[2]/gates[0] if gates[0] else np.nan,
                 selected=float(np.mean([v for r in pair for v in r["rounds"]])))
    return point


def report(records, order, seeds, panel):
    tasks = pd.DataFrame([score([records[t, s, m] for s in seeds]) for t in order for m in ARMS])
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    effects = base.effects(tasks, panel, COMPARISONS)
    return dict(tasks=tasks, means=tasks.groupby("model", as_index=False).mean(numeric_only=True),
                effects=pd.DataFrame(effects))


def tables(rows):
    past = {(r["task"], r["seed"]): r for r in map(json.loads, (prev.OUT/"runs.jsonl").read_bytes().splitlines())
            if r["outer"] == OUTER}
    records = {}
    for key, r in zip(jobs(), rows, strict=True):
        t, s, m = key
        p = past[t, s]
        ref = p["components"][0]
        meta = {k: p[k] for k in exp.SHARED}
        meta["split_hash"] = ref["split_hash"]
        check(key, r, meta)
        if m == "plain" and (r["attribution"]["raw_hash"] != ref["raw_hash"]
                              or any(r[k] != ref[k] for k in ("rounds", "weights", "curves_hash", "pred_hash"))):
            raise ValueError("Baseline mismatch")
        records[key] = r
    return report(records, json.loads((OUT/"protocol.json").read_bytes())["order"], SEEDS, "small")


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
