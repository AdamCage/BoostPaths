"""Training-only pilot of pair validation with matched final refits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from data66 import OUT, cases, location, unpack
from threadpoolctl import threadpool_limits

from boostpaths import decisionpair as dp
from boostpaths.validated_kernel import evidence, paths_validated

POLICIES = ["fresh", "always", "local", "v0", "v05", "v1", "v15"]
THRESHOLDS = [0.0, 0.5, 1.0, 1.5]


def base(x, y, q, seed):
    anchor = dp.gate_paths(x, y, seed)
    gate = sum(a.margins(q, (32, 64, 128, 256, 512)) for a in anchor) / len(anchor)
    smooth = dp.WeightedRanks.fit(x, y).margin(q)
    return np.column_stack((gate, smooth)) - dp.baseline(y)


def raw_pair(x, y, q, seed):
    b = dp.baseline(y)
    fixed = np.ones((2, 128), dtype=bool)
    fixed[:, 0] = False
    pairs = [
        dp.paths(x, y, seed, "fresh", members=2),
        dp.paths_local(x, y, seed, fixed=fixed),
        dp.paths_local(x, y, seed),
    ]
    return np.column_stack([dp.pair_parts(f, q) - [b, 0] for f in pairs]), pairs


def save(j):
    x, y, test, truth, folds, seed = unpack(j)
    b = dp.baseline(y)
    cv = np.zeros((len(y), 12))
    full = np.zeros((len(test), 20))
    counts = np.zeros((len(POLICIES), 3))
    scores = {}
    if folds:
        for i, (a, v) in enumerate(folds):
            s = seed + 8192 * i
            cv[v, :6] = base(x[a], y[a], x[v], s)
            cv[v, 6:], fitted = raw_pair(x[a], y[a], x[v], s)
            ref = cv[v, 4:6] @ [0.7, 0.3] + dp.baseline(y[a])
            for key, vals in evidence(fitted[-1], x[v], y[v], ref).items():
                scores.setdefault(key, np.zeros(2))[:] += vals
        s = seed + 24576
        full[:, :6] = base(x, y, test, s)
        full[:, 6:12], fitted = raw_pair(x, y, test, s)
        for k, c in enumerate(THRESHOLDS):
            approved = {
                key
                for key, (u, v) in scores.items()
                if v > 0 and u > max(0.5 * v, c * np.sqrt(v))
            }
            pair = paths_validated(x, y, s, approved)
            fitted.append(pair)
            full[:, 12 + 2 * k : 14 + 2 * k] = dp.pair_parts(pair, test) - [b, 0]
            counts[k + 3, 0] = len(approved)
        for k, paths in enumerate(fitted):
            for path in paths:
                if path.trace.shape[1] < 10:
                    continue
                used = path.trace[:, 9].astype(bool)
                cols = path.columns()
                counts[k, 1] += used.sum()
                counts[k, 2] += (np.all(cols[:-1] == [0, 1], axis=1) & used[1:]).sum()
    assert np.isfinite(cv).all() and np.isfinite(full).all()
    np.savez(
        location(j),
        y=y,
        truth=truth,
        cv=cv,
        full=full,
        counts=counts,
        seed=seed,
        fallback=not bool(folds),
        proposals=len(scores),
    )


def init():
    global _threads
    _threads = threadpool_limits(limits=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("pilot", "transfer", "synthetic"))
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    (OUT / "pilot").mkdir(exist_ok=True, parents=True)
    js = list(cases(args.stage))
    t = perf_counter()
    save(js[0])
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        for i, _ in enumerate(pool.map(save, js[1:]), 2):
            if i % 100 == 0 or i == len(js):
                print(args.stage, i, round(perf_counter() - t, 1), flush=True)
