"""Cross-fit every ablation and reuse only identical predictions. No timings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np
import pandas as pd
import signal064
from inputs64 import HERE, cases, ss

from boostpaths.autopair import RankSmoother, combine, fold_features, replay_decision
from boostpaths.pairboost import (
    _margin,
    calibration_params,
    gate_paths,
    pair_parts,
    paths,
)


def forecast(x, y, test, folds, seed):
    if not folds:
        init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
        names = [
            "Gate",
            "Kernel",
            "NoPairs",
            "NoKernel",
            "AutoPair",
            "Fresh",
            "Always",
            "Signal",
            "Global",
            "JointAuto",
            "JointFresh",
            "JointAlways",
            "JointSignal",
            "JointGlobal",
        ]
        return {name: np.full(len(test), init) for name in names}, {
            "gain": 0.0,
            "spread": 0.0,
            "chosen": False,
        }
    xx = fold_features(x, y, folds, seed, 2)
    sub = seed + 24576
    g = _margin(gate_paths(x, y, sub), test)
    kernel = RankSmoother.fit(x, y).margin(test)
    gain, spread, chosen = replay_decision(y, xx[:, 1] + xx[:, 2], xx[:, 3] + xx[:, 4])
    decisions = {"gain": gain, "spread": spread, "chosen": chosen}
    result = {}

    def one(name, cv, z):
        slope, offset = calibration_params(cv, y)
        result[name] = slope * z + offset

    # Gate trains its affine calibrator on a contiguous OOF vector.
    # Copy to preserve the same floating-point reduction order as the estimator.
    one("Gate", xx[:, 0].copy(), g)
    one("Kernel", xx[:, 5], kernel)

    def mix(name, pair, full, *, paired=True, smooth=True):
        train = np.column_stack([xx[:, 0], pair, xx[:, 5]])
        coef = combine(train, y, paired=paired, smooth=smooth)
        final = np.column_stack([g, full, kernel])
        result[name] = final @ coef[:-1] + coef[-1]

    for name in ["Fresh", "Always", "Signal", "Global"]:
        if name in ("Fresh", "Always"):
            j = 1 if name == "Fresh" else 3
            cv = xx[:, j : j + 2]
            fitted = paths(
                x, y, sub, policy="fresh" if j == 1 else "coverage", members=2
            )
        else:
            algo = signal064.paths if name == "Signal" else signal064.paths_global
            cv = np.zeros((len(y), 2))
            for k, (a, v) in enumerate(folds):
                cv[v] = pair_parts(algo(x[a], y[a], seed + 8192 * k, members=2), x[v])
            fitted = algo(x, y, sub, members=2)
        full = pair_parts(fitted, test)
        mix(name, cv, full)
        one("Joint" + name, cv.sum(axis=1), full.sum(axis=1))
        if name == ("Always" if chosen else "Fresh"):
            result["AutoPair"] = result[name]
            result["JointAuto"] = result["Joint" + name]
            mix("NoPairs", cv, full, paired=False)
            mix("NoKernel", cv, full, smooth=False)
        # One full path can win in consecutive rounds without using the spare slot.
        decisions[name + "_wins"] = int(sum(p.trace[:, 5].sum() for p in fitted))
    return result, decisions


def job(j):
    sim = len(j) == 4
    meta, x, y, test, yt, folds, seed = ss.synthetic(*j) if sim else ss.real(j)
    preds, decisions = forecast(x, y, test, folds, seed)
    assert len(preds) == 14
    return [
        {
            **meta,
            **decisions,
            "model": name,
            **ss.metrics(yt, z, sim),
            "hash": sha256(np.ascontiguousarray(z, dtype="<f8").tobytes()).hexdigest(),
        }
        for name, z in preds.items()
    ]


def run(batch, jobs, workers, check):
    rows = job(jobs[0])
    with ProcessPoolExecutor(workers) as pool:
        for i, b in enumerate(pool.map(job, jobs[1:]), 2):
            rows.extend(b)
            if i % 96 == 0:
                print(batch, i, len(jobs), flush=True)
    file = HERE / ("ab_" + batch + ".csv.gz")
    data = pd.DataFrame(rows)
    if check:
        pd.testing.assert_frame_equal(
            data,
            pd.read_csv(file),
            check_dtype=False,
            check_exact=False,
            atol=1.0e-10,
            rtol=1.0e-9,
        )
    else:
        data.to_csv(
            file,
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0},
        )
    print(batch, len(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    sim = [
        (n, p, r, h)
        for r in range(6400, 6432)
        for n in (64, 128)
        for p in (12, 128)
        for h in (*ss.LAWS, "mixed", "shift")
    ]
    run("sim", sim, args.workers, args.check)
    run(
        "real",
        [j for batch in ("development", "new") for j in cases(batch)],
        args.workers,
        args.check,
    )
