"""Directly compare fitted public estimators with shared-path development calculations."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

from . import run
from research.tail096 import run as small
from boostpaths.tail import TailBoost
import numpy as np
import pandas as pd


def verify(job):
    large, task, seed, expected = job
    if large:
        x, y, test, yt = run.source.load(task)
        _, val = run.source.old.bench.previous.split(x, y, seed)
    else:
        x, y, test, yt, train, val = small.data(task, seed)
    model = TailBoost(random_state=seed, large=large).fit(x, y, validation_indices=val)
    logits = model.decision_function(test)
    metrics = run.source.old.bench.metrics(logits, yt) if large else small.pilot.metrics(logits, yt)
    for k in ("logloss", "brier", "auc"):
        np.testing.assert_allclose(metrics[k], expected[k], atol=2e-13, rtol=0.)
    if metrics["pred_hash"] != expected["pred_hash"]:
        raise ValueError(f"{task} does not reproduce the selected predictions")
    return task


def jobs():
    with gzip.open("results/097/runs.jsonl.gz", "rt") as file:
        rows = [r for r in map(json.loads, file) if r["panel"] == "accuracy"
                and r["temperature"] == .5 and r["disagreement"] == 0 and r["shrink"] == .05]
    selected = pd.read_csv("results/099/means.csv").iloc[0].arm
    if selected != TailBoost().large_shrink or len(rows) != 53:
        raise ValueError("Selected rule differs from public estimator")
    big = pd.read_csv("results/099/tasks.csv")
    large = [(True, r.task, run.source.old.large.SEED, r._asdict())
             for r in big[big.arm == selected].itertuples()]
    if len(large) != len(run.TASKS):
        raise ValueError("Incomplete large fits")
    return large+[(False, r["task"], r["seed"], r) for r in rows]


if __name__ == "__main__":
    run.source.check()
    run.source.old.bench.warm()
    with ProcessPoolExecutor(7, initializer=run.source.old.bench.warm) as pool:
        verified = list(pool.map(verify, jobs()))
    print(f"Matched {len(verified)} prediction hashes from 097 and 099.")
