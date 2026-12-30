"""Development on the four sources in 092, isolated sixth tree only."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

from research.full094 import run as old
from boostpaths.compact_six import CompactBoostSix
from boostpaths.tail_tree import train_path
from boostpaths.pathcontrast import path_weights
import numpy as np
import pandas as pd

OUT = Path("results/098")
GRID = {
    # depth, lambda, learning rate, probability mixture
    "original": (7, 3., .12, 0.),
    "full": (7, 3., .12, 0.),
    "focus": (7, 3., .12, .8),
    "deep": (8, 3., .12, 0.),
    "deep_focus": (8, 3., .12, .8),
    "fast": (8, 3., .20, 0.),
    "fast_focus": (8, 3., .20, .8),
    "weak": (8, 1., .12, 0.),
    "weak_focus": (8, 1., .12, .8),
    "light": (8, .3, .10, 0.),
    "light_focus": (8, .3, .10, .8),
}


def load(task):
    with np.load(old.CACHE/(task+".npz"), allow_pickle=False) as arrays:
        return tuple(arrays[k] for k in ("x", "y", "test", "yt"))


def fit(job):
    task, method = job
    x, y, test, yt = load(task)
    seed = old.large.SEED
    tr, val = old.bench.previous.split(x, y, seed)
    start = time.process_time()
    depth, l2, rate, prob = GRID[method]
    model = CompactBoostSix(random_state=seed)
    def path(n):
        return model._path(5, int(n)).set_params(depth=depth, l2=l2, learning_rate=rate)
    opts = dict(large=method != "original", importance=prob)
    tuning, _ = train_path(path(768), x[tr], y[tr], (x[val], y[val]), trace_rows=slice(0, 0), **opts)
    curve = tuning.validation_loss_
    n = int(path_weights([curve], len(val))[0][0])
    fitted, _ = train_path(path(n), x, y, **opts)
    cpu = time.process_time()-start
    return dict(task=task, method=method, evaluated=len(curve), rounds=n, cpu=cpu,
                **old.bench.metrics(fitted.decision_function(test), yt))


def check():
    setup = json.loads(old.large.PROTOCOL.read_bytes())
    if not all((old.CACHE/(t+".npz")).is_file() for t in setup["data"]):
        old.large.prepare()
    for task, ref in setup["data"].items():
        if old.bench.run.digest(*load(task)) != ref["data_hash"]:
            raise ValueError(f"Data mismatch {task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=13)
    args = parser.parse_args()
    file = OUT/"tasks.csv"
    tasks = ["airservice", "vehicleloan", "kickfund", "motorcycle"]
    jobs = [(t, name) for t in tasks for name in GRID]
    if args.build or args.replay:
        check()
        old.bench.warm()
        with ProcessPoolExecutor(args.workers, initializer=old.bench.warm) as pool:
            futures = [pool.submit(fit, j) for j in jobs]
            for i, done in enumerate(as_completed(futures)):
                row = done.result()
                print(i+1, len(futures), row["task"], row["method"], round(row["cpu"], 2), flush=True)
            actual = pd.DataFrame([f.result() for f in futures])
        if args.build:
            file.write_bytes(actual.to_csv(index=False, lineterminator="\n").encode())
        else:
            pd.testing.assert_frame_equal(actual.drop(columns="cpu"), pd.read_csv(file).drop(columns="cpu"),
                                          atol=1e-12, rtol=0.)
    data = pd.read_csv(file)
    if list(zip(data.task, data.method)) != jobs:
        raise ValueError("Incomplete fits")
    ref = pd.read_csv("results/094/tasks.csv")
    for now, then in (("original", "base"), ("full", "both")):
        rows = data[data.method == now].set_index("task").loc[tasks]
        other = ref[ref.variant == then].set_index("task").loc[tasks]
        np.testing.assert_array_equal(rows["rounds"], other["rounds"])
        np.testing.assert_allclose(rows.logloss, other.standalone, rtol=0, atol=1e-10)
    means = data.groupby("method")[["logloss", "brier", "auc", "cpu"]].mean().sort_values("logloss")
    blob = means.to_csv(lineterminator="\n", float_format="%.12g").encode()
    if args.build:
        (OUT/"means.csv").write_bytes(blob)
    elif blob != (OUT/"means.csv").read_bytes():
        raise ValueError("Summary mismatch")
    print(means.round(6).to_string())


if __name__ == "__main__":
    main()
