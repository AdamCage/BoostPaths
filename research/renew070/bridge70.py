"""Recompute three-seed variants on the 069 transfer permutations."""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
for k in ("MKL", "NUMEXPR", "NUMBA", "OMP", "OPENBLAS", "VECLIB"):
    os.environ[k + "_NUM_THREADS"] = "1"
sys.path.insert(0, str(HERE.parent / "policy069"))
import budget70 as b
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

old = b.old
CONTROL = ("Probe", "Gate", "CatWide")


def init():
    global _threads
    _threads = threadpool_limits(limits=1)


def one(data):
    meta, x, y, test, yt, folds, seed = data
    z0 = np.full(len(test), float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))))
    sums = {}
    checks = {}
    for i in range(3):
        s = old.stream_seed(seed, i)
        f = b.split(x, y, s, folds, i) if folds else []
        meta[f"seed{i + 1}"] = s
        meta[f"block{i + 1}"] = (
            old.digest(np.concatenate([v for _, v in f])) if folds else "none"
        )
        if folds:
            pursuit = b.fit("Pursuit", x, y, f, s)
            fixed = b.fit("Pursuit", x, y, folds, s) if i else pursuit
        for key in ("fixed", "varied"):
            m = (fixed if key == "fixed" else pursuit) if folds else None
            for name in ("Off", "Pursuit"):
                z = (
                    (
                        m.base_margin(test)
                        if name == "Off"
                        else m.decision_function(test)
                    )
                    if folds
                    else z0
                )
                col = f"{key}_{name}"
                sums[col] = sums.get(col, 0.0) + z
                if col == "fixed_Off":
                    checks[f"Off{i + 1}"] = sums[col] / (i + 1) if folds else z0
        for name in CONTROL:
            z = b.fit(name, x, y, f, s).decision_function(test) if folds else z0
            col = f"varied_{name}"
            sums[col] = sums.get(col, 0.0) + z
            if i == 0:
                checks[name + "1"] = z

    def loss(z):
        return float(np.mean(np.logaddexp(0.0, z) - yt * z))

    for k, z in sums.items():
        meta[k] = loss(z / 3 if folds else z0)
    for k, z in checks.items():
        meta[k] = loss(z)
        meta["hash_" + k] = old.digest(z)
    return meta


def jobs():
    for j in old.jobs("transfer", 690201, 3):
        meta, *data = old.ss.real(j)
        meta["data_hash"] = old.matrix_hash(j)
        yield meta, *data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 10), default=9)
    args = parser.parse_args()
    t = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        futures = [pool.submit(one, j) for j in jobs()]
        for fut in as_completed(futures):
            rows.append(fut.result())
            if len(rows) % 30 == 0 or len(rows) in (1, 588):
                print(len(rows), round(time.perf_counter() - t, 1), flush=True)
    assert len(rows) == 588
    frame = pd.DataFrame(rows).sort_values(old.KEYS)
    frame.to_csv(
        HERE / "bridge_cases.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
