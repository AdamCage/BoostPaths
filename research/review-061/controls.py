"""Exploratory controls on the published 061 splits. No sealed sources."""

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "maxbias"))
import study

# isort: split
import numpy as np
import pandas as pd
from competitors import CAT_GRID, _cat, calibration_params
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from boostpaths.maxbias import MaxBiasBoost
from boostpaths.search import SearchBoost
from boostpaths.symmetric import _margin

CS = (0.01, 0.1, 1.0, 10.0)
FIXED = {"depth": 3, "iterations": 512, "learning_rate": 0.04}
assert FIXED == CAT_GRID[2]


def predictions(x, y, test, seed, cs):
    scaler = StandardScaler().fit(x)
    out = {}
    for c in cs:
        lr = LogisticRegression(C=c, max_iter=2000, tol=1e-8).fit(
            scaler.transform(x), y
        )
        assert lr.n_iter_.max() < 2000
        out[c] = lr.decision_function(scaler.transform(test))
    z = [_cat(x, y, test, seed + m, FIXED) for m in range(3)]
    out["CatD3"] = z[0]
    out["CatD3x3"] = np.mean(z, axis=0)
    # Match the public FB3 comparator and keep the first path before averaging.
    paths, _ = MaxBiasBoost(mode="fb", fixed3=True)._run(x, y, seed)
    out["FB3x1"] = _margin(paths[:1], test)
    out["FB3check"] = _margin(paths, test)
    plain, _ = SearchBoost(policy="profile", center=False)._run(x, y, seed)
    out["F"] = _margin(plain, test)
    return out


def evaluate(job):
    _, _, _, n, x, y, tr, te, folds, seed = job
    meta = study.metadata(job)
    assert len(folds) == 3 and not meta["fallback"]
    train_x, train_y = x[tr], y[tr]
    oof = {}
    for k, (a, v) in enumerate(folds):
        for name, z in predictions(
            train_x[a], train_y[a], train_x[v], seed + 8192 * k, CS
        ).items():
            oof.setdefault(name, np.full(n, np.nan))[v] = z
    assert all(np.isfinite(z).all() for z in oof.values())
    best = min(CS, key=lambda c: study.metrics(train_y, oof[c])["loss"])
    fitted = predictions(train_x, train_y, x[te], seed + 24576, [best])
    rows = []
    for name, z in fitted.items():
        a, b = calibration_params(oof[name], train_y)
        raw = study.metrics(y[te], z)
        rows.append(
            dict(
                **meta,
                model="LRcv" if name == best else name,
                C=best if name == best else None,
                slope=a,
                intercept=b,
                **study.metrics(y[te], a * z + b),
                **{"raw_" + k: val for k, val in raw.items()},
            )
        )
    return rows


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--workers", type=int, default=3)
    arg.add_argument("--check", action="store_true")
    args = arg.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        blocks = pool.map(evaluate, list(study.jobs("new")))
        df = pd.DataFrame([row for block in blocks for row in block])
    assert len(df) == 864
    cols = study.KEY + ["train_hash", "test_hash", "fold_hash", "seed"]
    ref = study.read(HERE.parent / "maxbias/new.csv").query("model == 'FB3'")
    check = df.query("model == 'FB3check'").merge(ref, on=cols, validate="1:1")
    assert len(check) == 144
    for m in ["loss", "brier", "auc", "raw_loss", "raw_brier", "raw_auc"]:
        np.testing.assert_allclose(
            check[m + "_x"], check[m + "_y"], atol=1e-11, rtol=0.0
        )
    print(df.groupby(["B", "model"])[["loss", "raw_loss", "auc"]].mean())
    path = HERE / "controls.csv"
    if args.check:
        pd.testing.assert_frame_equal(df, study.read(path), atol=1e-10, rtol=1e-10)
    else:
        df.to_csv(path, index=False, lineterminator="\n")
