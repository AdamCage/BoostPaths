"""Odd-in-both projection knockout with the fitted state and calibration held fixed."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from simulation import ENDPOINTS, HERE, KEYS, PrefixBoost, dataset, design, save

from boostpaths.symmetric_kernel import predict_path


def project(path, take, mirrors):
    n = len(mirrors) // 4
    if not take.any():
        return np.zeros(n)
    v = predict_path(
        mirrors,
        0.0,
        path.splits[take],
        path.cuts[take],
        path.values[take],
        np.array([take.sum()], dtype=np.int64),
    )
    a, b, c, d = v.reshape(4, n)
    return ((a - b) - (c - d)) * 0.25


def parts(model, test):
    mirrors = np.tile(test, (4, 1))
    n = len(test)
    mirrors[n : 2 * n, 0] *= -1
    mirrors[2 * n : 3 * n, 1] *= -1
    mirrors[3 * n :, :2] *= -1
    pieces = {k: np.zeros(n) for k in ("new", "held", "uninterrupted")}
    counts = {k: 0 for k in pieces}
    for path, trace in zip(model.paths_, model.trace_, strict=True):
        splits = path.splits
        stop = np.cumprod(trace[:, :, 2] > 0, axis=1).sum(axis=1)
        recovered = (splits >= 0).sum(axis=1) > stop
        before = np.arange(splits.shape[1])[None, :] < stop[:, None]
        pair = (splits == 0).any(axis=1) & (splits == 1).any(axis=1)
        held = ((splits == 0) & before).any(axis=1) & ((splits == 1) & before).any(
            axis=1
        )
        for tag, group in (
            ("new", recovered & ~held),
            ("held", recovered & held),
            ("uninterrupted", ~recovered),
        ):
            select = group & pair
            counts[tag] += int(select.sum())
            pieces[tag] += project(path, select, mirrors) / 3.0
    pieces["recovered"] = pieces["new"] + pieces["held"]
    counts["recovered"] = counts["new"] + counts["held"]
    pieces["all"] = pieces["recovered"] + pieces["uninterrupted"]
    counts["all"] = counts["recovered"] + counts["uninterrupted"]
    return pieces, counts


def one(args):
    i, h, t = args
    x, y, test, p, seed, _cvseed, folds = dataset(KEYS["main"], i, h, t)
    rows = []

    def risk(v):
        return np.mean(np.logaddexp(0.0, v) - p * v)

    for name in ("gate", "early"):
        est = PrefixBoost(mode=name, seed=seed).fit(x, y, folds=folds)
        parts_z, n = parts(est, test)
        z = est.raw_margin(test)
        a, b = est.coef_
        cal = a * z + b
        if name == "early":
            assert n["recovered"] == 0
        for tag, v in parts_z.items():
            if name == "early" and tag != "all":
                continue
            rows.append(
                {
                    "rep": i,
                    "shape": h,
                    "theta": t,
                    "model": name,
                    "part": tag,
                    "trees": n[tag],
                    "raw": risk(z),
                    "cal": risk(cal),
                    "cost_raw": risk(z - v) - risk(z),
                    "cost_cal": risk(cal - a * v) - risk(cal),
                    "signal": np.mean(v * (p - 0.5)),
                    "rms": np.sqrt(np.mean(v**2)),
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    size = design(
        pd.read_csv(HERE / "pilot.csv"), pd.read_csv(HERE / "pilot_grid.csv")
    )[0]
    jobs = [(i, h, t) for i in range(size) for h, t in ENDPOINTS]
    rows = one(jobs[0])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(one, jobs[1:]):
            rows.extend(batch)
    save(pd.DataFrame(rows), HERE / "projection.csv", args.check)
