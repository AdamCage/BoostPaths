"""Diagnostic OOF predictions on the development data. No measured times."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from inputs64 import HERE, pilot, ss
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from boostpaths.pairboost import _margin, gate_paths, pair_parts, paths


def transform(x, xt):
    a, b = [], []
    for z, col in zip(x.T, xt.T, strict=True):
        u = np.sort(z)
        if u[-1] == u[0]:
            continue
        for obs, vals in ((z, a), (col, b)):
            vals.append(
                (u.searchsorted(obs, side="left") + u.searchsorted(obs, side="right"))
                / len(x)
                - 1
            )
    if not a:
        return np.zeros((len(x), 1)), np.zeros((len(xt), 1))
    return np.array(a).T, np.array(b).T


def projection(k, y, lam):
    n = len(y)
    z = 2 * y - 1
    m = k[:n] + lam * np.eye(n)
    v = solve(m, np.column_stack([z, np.ones(n)]), assume_a="pos")
    mean = v[:, 0].sum() / v[:, 1].sum()
    f = mean + k[n:] @ (v[:, 0] - mean * v[:, 1])
    return 2 * np.arctanh(np.clip(f, -0.975, 0.975))


def kernels(x, y, xt):
    a, b = transform(x, xt)
    q = np.vstack((a, b))
    p = a.shape[1]
    d = cdist(q, a, "cityblock") / p
    d2 = cdist(q, a, "sqeuclidean") / p
    t = (1 - d / 2) ** 2
    k = np.exp(-1.35 * d2)
    l = q @ a.T / p
    h = (1 - d / 2) ** 6
    return np.column_stack(
        [projection(mat, y, lam) for mat in (t, k, l, h) for lam in (0.08, 0.5)]
    )


def basis(x, y, xt, seed):
    gate = _margin(gate_paths(x, y, seed), xt)
    f, r = [
        pair_parts(paths(x, y, seed, policy=policy, members=2), xt)
        for policy in ("fresh", "coverage")
    ]
    return np.column_stack([gate, f, r, kernels(x, y, xt)])


def job(j):
    meta, x, y, test, yt, folds, seed = ss.real(j)
    if not folds:
        cv = full = None
    else:
        cv = np.zeros((len(x), 13))
        for k, (a, v) in enumerate(folds):
            cv[v] = basis(x[a], y[a], x[v], seed + 8192 * k)
        full = basis(x, y, test, seed + 24576)
    return meta, y, yt, cv, full


def data(workers):
    items = list(pilot())
    yield job(items[0])
    with ProcessPoolExecutor(workers) as pool:
        for i, res in enumerate(pool.map(job, items[1:]), 2):
            yield res
            if i % 48 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    import pickle

    dest = HERE.parents[1] / "outputs" / "auto064"
    dest.mkdir(exist_ok=True, parents=True)
    records = list(data(a.workers))
    with (dest / "pilot.pkl").open("wb") as file:
        pickle.dump(records, file, protocol=5)
