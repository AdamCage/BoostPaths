"""065. Prespecified held-out simulations of local and fixed replay policies."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter_ns

for k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "NUMBA"):
    os.environ[k + "_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.parent / "auto064")]
from local65 import paths_local
from signal064 import paths_global
from signal_run import LAWS, generate, history, loss, stats

from boostpaths.direction import calibration_params
from boostpaths.pairboost import pair_parts, paths

MODELS = ("Fresh", "Always", "Global", "Static", "Local")
REPS = range(6500, 6560)
SIZES = (64, 128)
WIDTHS = (12, 128)


def fit(model, x, y, seed):
    if model == "Global":
        return paths_global(x, y, seed, members=2)
    if model in ("Local", "Static"):
        return paths_local(x, y, seed, clock=model == "Local")
    if model not in ("Fresh", "Always"):
        raise ValueError(model)
    return paths(x, y, seed, "fresh" if model == "Fresh" else "coverage", members=2)


def predict(fitted, x):
    return pair_parts(fitted, x).sum(axis=1)


def one(job):
    r, n, p, law = job
    x, y, test, truth, seed, folds = generate(job, stream=630301)
    rows = []
    for model in MODELS:
        oof = np.full(n, np.nan)
        for k, (a, v) in enumerate(folds):
            local = fit(model, x[a], y[a], seed + 8192 * k)
            oof[v] = predict(local, x[v])
        assert np.isfinite(oof).all()
        slope, offset = calibration_params(oof, y)
        full = fit(model, x, y, seed + 24576)
        raw = predict(full, test)
        trace = history("Joint" if model == "Always" else model, full, seed + 24576)
        stats_full = stats(trace, 128)
        assert stats_full["edges"] == 2 * (128 * p - 1)
        rows.append(
            {
                "repeat": r,
                "B": n,
                "p": p,
                "law": law,
                "model": model,
                "seed": seed,
                "raw": loss(truth, raw),
                "loss": loss(truth, slope * raw + offset),
                "slope": slope,
                "offset": offset,
                **stats_full,
            }
        )
    return rows


def timing():
    rows = []
    for n, p in product(SIZES, WIDTHS):
        x, y, _, _, seed, _ = generate((6500, n, p, "xor"), stream=630301)
        for model in MODELS:
            fit(model, x, y, seed + 24576)
        for trial in range(10):
            for j in range(len(MODELS)):
                model = MODELS[(j + trial) % len(MODELS)]
                start = perf_counter_ns()
                fit(model, x, y, seed + 24576)
                rows.append(
                    {
                        "B": n,
                        "p": p,
                        "trial": trial,
                        "position": j,
                        "model": model,
                        "ms": (perf_counter_ns() - start) / 1e6,
                    }
                )
    times = pd.DataFrame(rows)
    times.to_csv(HERE / "local_time.csv", index=False)
    print(times.groupby(["B", "p", "model"]).ms.median().unstack().round(4))


def run(args):
    jobs = list(product(REPS, SIZES, WIDTHS, LAWS))
    one(jobs[0])
    rows = []
    start = perf_counter_ns()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, batch in enumerate(pool.map(one, jobs), 1):
            rows.extend(batch)
            if i % 96 == 0:
                print(
                    i,
                    len(jobs),
                    round((perf_counter_ns() - start) / 1e9, 1),
                    flush=True,
                )
    data = pd.DataFrame(rows)
    assert len(data) == 5 * len(jobs) == 9600
    file = HERE / "local_rows.csv"
    if args.action == "build":
        data.to_csv(file, index=False, float_format="%.17g")
    else:
        pd.testing.assert_frame_equal(
            data,
            pd.read_csv(file),
            check_dtype=False,
            check_exact=False,
            atol=2e-10,
            rtol=1e-9,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "replay", "time"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    if args.action == "time":
        timing()
    else:
        run(args)
