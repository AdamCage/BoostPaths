"""Cache three absolute gain criteria, preserving the original pilot data."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from data66 import OUT, cases, location, unpack
from scale66 import read
from scout66 import dp, evidence, init, paths_validated

LIMITS = (2, 8, 24)


def path(j):
    return OUT / "gain" / location(j).name


def gain_data(j):
    x, y, test, yt, folds, seed = unpack(j)
    _, _, cv, full, _, _ = read(j)
    scores = {}
    for i, (a, v) in enumerate(folds):
        pair = dp.paths_local(x[a], y[a], seed + 8192 * i)
        ref = cv[v, 4:6] @ [0.7, 0.3] + dp.baseline(y[a])
        for key, (u, r) in evidence(pair, x[v], y[v], ref).items():
            scores[key] = scores.get(key, 0.0) + u - 0.5 * r
    result = np.zeros((len(yt), 6))
    counts = np.zeros((3, 3))
    if folds:
        for i, k in enumerate(LIMITS):
            approved = {key for key, w in scores.items() if w > np.log(k)}
            counts[i, 0] = len(approved)
            if not approved:
                result[:, i * 2 : i * 2 + 2] = full[:, 6:8]
                continue
            paths = paths_validated(x, y, seed + 24576, approved)
            result[:, i * 2 : i * 2 + 2] = dp.pair_parts(paths, test) - [
                dp.baseline(y),
                0.0,
            ]
            for tree in paths:
                flag = tree.trace[:, 9].astype(bool)
                counts[i, 1] += flag.sum()
                counts[i, 2] += (
                    np.all(tree.columns()[:-1] == [0, 1], axis=1) & flag[1:]
                ).sum()
    np.savez(path(j), pred=result, counts=counts, seed=seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    (OUT / "gain").mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(p.parse_args().workers, initializer=init) as pool:
        for stage in ("pilot", "synthetic"):
            js = list(cases(stage))
            list(pool.map(gain_data, js))
            print(stage, len(js), flush=True)
