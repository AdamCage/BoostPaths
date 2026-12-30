"""184. Conditional ablation of the Gaussian coefficient basis."""
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

from boostpaths import leaf_mixture, subtree
from research.subtree177 import repair
import numpy as np
import pandas as pd

p = repair.p
source = p.source
OUT = Path("results/184")
ARMS = {"leaf": 1., "leaf_half": .5}
PAIRS = (("nested","leaf"), ("half","leaf_half"), ("leaf","plain"), ("leaf_half","plain"))


def signature():
    cfg = repair.verified()
    files = ("research/leaf184/run.py", "research/leaf184/plan.md", "research/leaf184/method.md",
             "src/boostpaths/leaf_mixture.py", "results/177/validation.json", "results/177/runs.jsonl")
    return dict(order=cfg["order"], seeds=cfg["seeds"], methods=ARMS,
                files={f: source.hash_file(f) for f in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s, m) for t in panel["order"] for s in p.SEEDS for m in ARMS]


def leaf(ids, fanout, g, h, ridge, power, prior, nested):
    if not nested:
        raise ValueError("Expected nested prior")
    return leaf_mixture.integrate(ids, fanout, g, h, ridge, power, prior)


@lru_cache(maxsize=1)
def warm():
    p.warm()
    with patch.object(subtree, "integrate", leaf):
        x = np.random.default_rng(184).normal(size=(250, 7))
        subtree.SubtreeBoost(n_estimators=2).fit(x, np.arange(len(x)) % 2)


def fit(job):
    t, s, m = job
    data, meta = p.inputs(t, s)
    warm()
    with patch.object(subtree, "integrate", leaf):
        method = subtree.SubtreeBoost(random_state=s, power=ARMS[m])
        return p.measure(job, data, meta, p.SEEDS, method)


def tables(rows):
    records = {(r["task"],r["seed"],r["model"]): r
               for r in map(json.loads,(p.OUT/"runs.jsonl").read_bytes().splitlines())}
    for key, r in zip(jobs(), rows, strict=True):
        t, s, m = key
        old = records[t, s, "plain"]
        meta = {k: old[k] for k in (*p.exp.SHARED, "n_valid", "n_inner", "split_hash")}
        p.check(key, r, meta)
        records[key] = r
    order = json.loads((OUT/"protocol.json").read_bytes())["order"]
    df = pd.DataFrame([p.score([records[t,s,m] for s in p.SEEDS])
                       for t in order for m in (*p.ARMS,*ARMS)])
    df["rank"] = df.groupby("task").logloss.rank()
    return dict(tasks=df, means=df.groupby("model", as_index=False).mean(numeric_only=True),
                effects=pd.DataFrame(p.base.effects(df, "small", PAIRS)))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
