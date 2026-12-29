"""Matched single-seed and four-member ensembles on the pre-066 pilot only."""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for lib in ("OPENBLAS", "MKL", "NUMEXPR", "OMP", "NUMBA", "VECLIB"):
    os.environ[lib + "_NUM_THREADS"] = "1"
import budget69 as budget
import data66
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
FILE = HERE / "fold_cases.csv.gz"
MODELS = ("Probe", "Off", "Gate", "CatWide")
KEY = ["task", "repeat", "B"]
SCHEMES = ("fixed", "varied")


def risk(y, z):
    return float((np.logaddexp(0.0, z) - y * z).mean())


def stats(y, z):
    avg = z.mean(axis=0)
    member = risk(y, z)
    ensemble = risk(y, avg)
    assert member >= ensemble - 1e-13
    return {
        "single": risk(y, z[0]),
        "members": member,
        "loss": ensemble,
        "gap": member - ensemble,
        "variance": np.var(z, axis=0, ddof=1).mean(),
        "energy": np.mean(avg * avg),
    }


def pairs(seed, x, y, folds):
    for i in range(4):
        member_seed = budget.stream_seed(seed, i)
        fresh = folds
        if i and folds:
            state = int(np.random.default_rng([690502, seed, i]).integers(1 << 30))
            fresh = list(
                StratifiedKFold(3, shuffle=True, random_state=state).split(x, y)
            )
            assert any(
                not np.array_equal(a, b)
                for (_, a), (_, b) in zip(folds, fresh, strict=True)
            )
        yield member_seed, folds, fresh


def one(item):
    meta, x, y, test, yt, folds, seed = budget.ss.real(item)
    assert len(y) in (64, 128) and len(yt) > 0
    shape = (2, 4, len(test))
    z0 = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    z = {m: np.full(shape, z0) for m in MODELS}
    votes = np.zeros((2, 4), int)
    weights = np.zeros((2, 4))
    with threadpool_limits(limits=1):
        for i, (s, fixed, varied) in enumerate(pairs(seed, x, y, folds)):
            if not folds:
                break
            key = None
            for k, parts in enumerate((fixed, varied)):
                if k and i == 0:
                    for m in MODELS:
                        z[m][1, 0] = z[m][0, 0]
                    votes[1, 0] = votes[0, 0]
                    weights[1, 0] = weights[0, 0]
                    continue
                probe = budget.fit("Probe", x, y, parts, s)
                if k:
                    assert probe.decision_.pair == key
                else:
                    key = probe.decision_.pair
                z["Off"][k, i] = probe.base_margin(test)
                z["Probe"][k, i] = probe.decision_function(test)
                votes[k, i] = int(probe.replay_)
                weights[k, i] = probe.target_weight_
                assert votes[k, i] == int(weights[k, i] > 0)
                if not probe.replay_:
                    assert np.array_equal(z["Probe"][k, i], z["Off"][k, i])
                for name in ("Gate", "CatWide"):
                    z[name][k, i] = budget.fit(name, x, y, parts, s).decision_function(
                        test
                    )
    z["Adjustment"] = z["Probe"] - z["Off"]
    rows = []
    for name, p in z.items():
        assert np.isfinite(p).all() and np.array_equal(p[0, 0], p[1, 0])
        shift = p[1] - p[0]
        record = {k: meta[k] for k in KEY}
        record.update(
            model=name,
            seed=seed,
            fallback=int(not folds),
            held=len(yt),
            member_shift=0.5 * np.mean(shift[1:] ** 2),
            ensemble_shift=0.5 * np.mean(shift.mean(axis=0) ** 2),
        )
        for k, scheme in enumerate(SCHEMES):
            row = stats(yt, p[k])
            if name == "Adjustment":
                row = {"energy": row["energy"], "variance": row["variance"]}
            for label, val in row.items():
                record[scheme + "_" + label] = val
            if name == "Probe":
                record[scheme + "_mask"] = int(votes[k] @ np.array([1, 2, 4, 8]))
                record[scheme + "_weight"] = float(weights[k].mean())
        rows.append(record)
    return rows


def compute(n_workers):
    start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(one, j) for j in data66.jobs("pilot", 690501, 3)]
        assert len(futures) == 402
        for n, f in enumerate(as_completed(futures), 1):
            rows.extend(f.result())
            if n % 25 == 0 or n == 402:
                print(f"{n} / 402, {time.monotonic() - start:.1f} s", flush=True)
    return pd.DataFrame(rows).sort_values([*KEY, "model"]).reset_index(drop=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, choices=(1, 2, 3, 4, 5), default=5)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    frame = compute(args.workers)
    if not args.replay:
        frame.to_csv(
            FILE, index=False, mode="x", compression={"method": "gzip", "mtime": 0}
        )
    pd.testing.assert_frame_equal(
        pd.read_csv(FILE), frame, check_dtype=False, rtol=1e-11, atol=1e-12
    )
    print("All recorded aggregates match.")
