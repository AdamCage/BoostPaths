"""Development only. Share each trajectory across the complete prefix-mixture grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import time

from research.compact085 import pilot
from boostpaths.pathcontrast import path_weights
from boostpaths.tail import TailBoost, factor_prefixes, solve_prefixes, train_path, tune
import numpy as np
import pandas as pd

OUT = Path("results/096")
GRID = list(product((0., .5, .9, 1.), (.5, 1., 2., 4.)))


def options(curves, traces, y):
    rounds, weights = path_weights(curves, len(y))
    yield "median", weights, [np.eye(1, n, k=n-1)[0] for n in rounds], 0., 0
    for blend, temp in GRID:
        w, gap, count = solve_prefixes(curves, traces, y, blend, temp)
        weights, parts = factor_prefixes(w, list(map(len, curves)), .99)
        yield f"a{blend:g}_t{temp:g}", weights, parts, gap, count


def predict(prefixes, weights, parts):
    return sum(w*(p @ f[:len(p)]) for w, p, f in zip(weights, parts, prefixes, strict=True))


def data(task, seed):
    loader = pilot.more if seed == 74011 else pilot.panel
    x, y, test, yt = loader.load_split(task, seed)
    train, val = pilot.run.run.inner_split(x, seed)
    return x, y, test, yt, train, val


def work(job):
    task, seed, independent = job
    x, y, test, yt, train, val = data(task, seed)
    model = TailBoost(random_state=seed, independent=independent, large=False)
    start = time.process_time()
    curves, traces = tune(model, x, y, train, val)
    tune_cpu = time.process_time()-start
    start = time.process_time()
    configs = list(options(curves, traces, y[val]))
    cost = time.process_time()-start
    del traces
    predictions = []
    for i, curve in enumerate(curves):
        path, _ = train_path(model._path(i, len(curve)), x, y)
        predictions.append(np.array(list(path.staged_decision_function(test))))
    rows = []
    for name, weights, parts, gap, count in configs:
        prediction = predict(predictions, weights, parts)
        rows.append(dict(task=task, seed=seed, independent=independent, config=name,
                         n=len(x), p=x.shape[1], tune_cpu=tune_cpu, grid_cpu=cost,
                         steps=sum(map(len, parts)), effective=1/(weights@weights),
                         gap=gap, iterations=count, **pilot.metrics(prediction, yt)))
    return rows


def jobs():
    previous = pd.read_csv("results/076/tuning.csv")
    order = previous.groupby(["task", "seed"]).cpu.max().sort_values(ascending=False)
    return [(t, int(s), i) for (t, s) in order.index for i in (False, True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=13)
    args = parser.parse_args()
    file = OUT/"tasks.csv"
    if args.build or args.replay:
        pilot.warm()
        with ProcessPoolExecutor(args.workers, initializer=pilot.warm) as pool:
            futures = [pool.submit(work, job) for job in jobs()]
            for i, done in enumerate(as_completed(futures)):
                done.result()
                if (i+1) % 10 == 0:
                    print(i+1, len(futures), flush=True)
            actual = pd.DataFrame([r for f in futures for r in f.result()])
        if args.build:
            file.write_bytes(actual.to_csv(index=False, lineterminator="\n").encode())
        else:
            times = ["tune_cpu", "grid_cpu"]
            pd.testing.assert_frame_equal(actual.drop(columns=times),
                                          pd.read_csv(file).drop(columns=times), rtol=0., atol=1e-10)
    data = pd.read_csv(file)
    counts = data.groupby(["config", "independent"]).size()
    if len(counts) != 34 or not (counts == 53).all() or len(data.drop_duplicates(
            ["config", "independent", "task", "seed"])) != len(data):
        raise ValueError("Incomplete pilot")
    stats = data.groupby(["config", "independent"])[[
        "logloss", "brier", "auc", "gap", "steps", "effective", "iterations"]].mean().sort_values("logloss")
    blob = stats.to_csv(lineterminator="\n", float_format="%.12g").encode()
    if args.build:
        (OUT/"means.csv").write_bytes(blob)
    elif blob != (OUT/"means.csv").read_bytes():
        raise ValueError("Summary mismatch")
    print(stats.round(6).to_string())


if __name__ == "__main__":
    main()
