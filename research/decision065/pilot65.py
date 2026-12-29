"""Cache training-fold and final predictions for development. No test-guided learner."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from inputs65 import OUT, jobs, ss

from boostpaths.autopair import RankSmoother
from boostpaths.pairboost import gate_paths, pair_parts, paths


def baseline(y):
    return float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))


def raw(x, y, test, seed):
    anchor = gate_paths(x, y, seed)
    g = sum(a.margins(test, (32, 64, 128, 256, 512)) for a in anchor) / len(anchor)
    fresh, always = [
        pair_parts(paths(x, y, seed, p, members=2), test) for p in ("fresh", "coverage")
    ]
    kernel = RankSmoother.fit(x, y).margin(test)
    return np.column_stack((g, fresh, always, kernel, np.full(len(test), baseline(y))))


def compute(j):
    meta, x, y, test, yt, folds, seed = ss.real(j)
    cv = np.zeros((len(y), 11))
    if folds:
        for i, (a, v) in enumerate(folds):
            cv[v] = raw(x[a], y[a], x[v], seed + 8192 * i)
        final = raw(x, y, test, seed + 24576)
    else:
        final = np.zeros((len(yt), 11))
    return meta, y, yt, cv, final


def path(j):
    return OUT / "pilot" / ("_".join(map(str, j[:4])) + ".npz")


def save(j):
    meta, y, yt, cv, final = compute(j)
    np.savez(path(j), y=y, yt=yt, cv=cv, final=final, seed=meta["seed"])


def load(j):
    meta = ss.study.metadata(j)
    with np.load(path(j), allow_pickle=False) as f:
        assert int(f["seed"]) == meta["seed"]
        return meta, f["y"], f["yt"], f["cv"], f["final"]


def pilot():
    yield from jobs("pilot", 650101, 4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    (OUT / "pilot").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(p.parse_args().workers) as pool:
        for i, _ in enumerate(pool.map(save, pilot()), 1):
            if i % 80 == 0 or i == 536:
                print(i, flush=True)
