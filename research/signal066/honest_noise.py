"""Noise size of the actual 066 screening and final replay rule, synthetic only."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

for key in ("NUMBA", "OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS"):
    os.environ[key + "_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.parent / "auto064")]
from signal_run import generate

from boostpaths import decisionpair as dp
from boostpaths import validated_kernel as vk

REPS = range(9300, 9556)
SIZES = (64, 128)
CUTS = (0.0, 0.5, 1.0, 1.5)


def one(job):
    r, n = job
    x, y, _, _, seed, folds = generate((r, n, 128, "noise"), stream=630301)
    agg = {}
    for i, (a, v) in enumerate(folds):
        s = seed + 8192 * i
        gate = dp.gate_paths(x[a], y[a], s)
        margins = sum(
            path.margins(x[v], (32, 64, 128, 256, 512)) for path in gate
        ) / len(gate)
        kernel = dp.WeightedRanks.fit(x[a], y[a]).margin(x[v])
        prior = dp.baseline(y[a])
        ref = (np.column_stack((margins[:, 4], kernel)) - prior) @ [0.7, 0.3] + prior
        pair = dp.paths_local(x[a], y[a], s)
        scores = vk.evidence(pair, x[v], y[v], ref)
        keys = list(scores)
        assert len(keys) <= 8
        if not keys:
            continue
        contrib = sum(vk._contributions(path, x[v], keys) for path in pair) / len(pair)
        diff = (
            np.logaddexp(0.0, ref + contrib) - np.logaddexp(0.0, ref) - contrib * y[v]
        ).sum(axis=1)
        for key, d in zip(keys, diff, strict=True):
            u, bound = scores[key]
            assert d <= -u + 0.5 * bound + 1.0e-11
            agg.setdefault(key, np.zeros(3))[:] += [u, bound, d]
    rows = []
    for tau in CUTS:
        approved = {
            key
            for key, (u, b, _) in agg.items()
            if b > 0 and u > max(0.5 * b, tau * np.sqrt(b))
        }
        assert all(agg[key][2] < 1.0e-11 for key in approved)
        full = vk.paths_validated(x, y, seed + 24576, approved)
        repeats = sum(int(path.trace[:, 9].sum()) for path in full)
        for path in full:
            actual = np.flatnonzero(path.trace[:, 9])
            assert all(tuple(cols) in approved for cols in path.columns()[actual - 1])
        rows.append(
            {
                "repeat": r,
                "B": n,
                "tau": tau,
                "seed": seed,
                "candidates": len(agg),
                "approved": len(approved),
                "replays": repeats,
            }
        )
    return rows


def summary(data):
    for (n, tau), group in data.groupby(["B", "tau"]):
        assert len(group) == len(REPS) and set(group["repeat"]) == set(REPS)
        row = {
            "B": n,
            "tau": tau,
            "histories": len(group),
            "candidates": group.candidates.mean(),
        }
        for name in ("approved", "replays"):
            count = int(group[name].gt(0).sum())
            interval = binomtest(count, len(group)).proportion_ci(
                confidence_level=0.95, method="exact"
            )
            row.update(
                {
                    name + "_mean": group[name].mean(),
                    name + "_n": count,
                    name + "_rate": count / len(group),
                    name + "_lo": interval.low,
                    name + "_hi": interval.high,
                }
            )
        yield row


def main(args):
    rows = HERE / "honest_noise_rows.csv"
    report = HERE / "honest_noise_summary.csv"
    if args.action == "check":
        data = pd.read_csv(rows)
        reps = [REPS.start, REPS.stop - 1]
    else:
        reps = REPS
    jobs = list(product(reps, SIZES))
    records = one(jobs[0])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, batch in enumerate(pool.map(one, jobs[1:]), 2):
            records.extend(batch)
            if i % 128 == 0:
                print(i, len(jobs), flush=True)
    observed = pd.DataFrame(records)
    if args.action == "build":
        data = observed
        data.to_csv(rows, index=False, float_format="%.17g")
    else:
        if args.action == "replay":
            data = pd.read_csv(rows)
        pd.testing.assert_frame_equal(
            data[data["repeat"].isin(reps)].reset_index(drop=True),
            observed,
            check_dtype=False,
        )
    assert len(data) == len(REPS) * len(SIZES) * len(CUTS)
    totals = pd.DataFrame(summary(data))
    if args.action == "build":
        totals.to_csv(report, index=False, float_format="%.17g")
    else:
        pd.testing.assert_frame_equal(
            pd.read_csv(report),
            totals,
            check_dtype=False,
            check_exact=False,
            atol=2.0e-12,
            rtol=1.0e-12,
        )
    print(totals.round(5).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "check", "replay"))
    cli.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    main(cli.parse_args())
