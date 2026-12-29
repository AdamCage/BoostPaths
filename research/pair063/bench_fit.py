"""063. Fit internal-CV XGBoost, sklearn Hist and standard LightGBM on known data."""

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"
sys.path[:0] = [str(HERE.parent / "maxbias"), str(HERE.parents[1] / "src")]
import competitors
import lightgbm as lgb
import numpy as np
import pandas as pd
import study
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

# Rounds, eta, depth, leaves, ridge, minimal leaf count, XGB min child weight, features.
GRID = (
    (128, 0.04, 2, 4, 1.0, 4, 1.0, 1.0),
    (256, 0.04, 2, 4, 3.0, 8, 2.0, 1.0),
    (128, 0.06, 3, 8, 1.0, 4, 1.0, 0.7),
    (256, 0.04, 3, 8, 1.0, 2, 0.5, 1.0),
    (256, 0.04, 5, 31, 3.0, 5, 1.0, 0.7),
    (100, 0.1, 6, 31, 1.0, 8, 1.0, 1.0),
)
RAW = HERE / "bench_fits.csv"
KEY = study.KEY + ["model"]
META = [
    "panel",
    "task",
    "repeat",
    "B",
    "p",
    "seed",
    "train_hash",
    "test_hash",
    "fold_hash",
    "positives",
    "test_count",
    "fallback",
]
SCORES = ["loss", "raw_loss", "brier", "raw_brier", "auc", "raw_auc"]


def xgb_predict(x, y, query, seed, config):
    trees, rate, depth, _, ridge, _, weight, frac = config
    params = {
        "nthread": 1,
        "tree_method": "hist",
        "max_bin": 256,
        "device": "cpu",
        "objective": "binary:logistic",
        "eta": rate,
        "max_depth": depth,
        "reg_lambda": ridge,
        "min_child_weight": weight,
        "colsample_bytree": frac,
        "seed": int(seed) % 2**31,
        "grow_policy": "depthwise",
    }
    train = xgb.DMatrix(x, label=y, nthread=1)
    model = xgb.train(params, train, num_boost_round=trees)
    assert model.num_boosted_rounds() == trees
    return model.inplace_predict(query, predict_type="margin")


def hist_predict(x, y, query, seed, config):
    trees, rate, depth, leaves, ridge, minimum, _, frac = config
    model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=rate,
        max_iter=trees,
        max_leaf_nodes=leaves,
        max_depth=depth,
        min_samples_leaf=minimum,
        l2_regularization=ridge,
        max_features=frac,
        max_bins=255,
        early_stopping=False,
        random_state=seed % 2**32,
        categorical_features=None,
    ).fit(x, y)
    assert model.n_iter_ == trees
    return model.decision_function(query)


def lgb_predict(x, y, query, seed, config):
    trees, rate, depth, leaves, ridge, minimum, _, frac = config
    params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "extra_trees": False,
        "max_depth": depth,
        "num_leaves": leaves,
        "min_data_in_leaf": minimum,
        "lambda_l2": ridge,
        "learning_rate": rate,
        "max_bin": 255,
        "min_data_in_bin": 1,
        "enable_bundle": False,
        "deterministic": True,
        "num_threads": 1,
        "force_col_wise": True,
        "verbosity": -1,
        "seed": seed % 2**31,
        "feature_fraction": frac,
    }
    model = lgb.train(
        params,
        lgb.Dataset(x, label=y),
        num_boost_round=trees,
        keep_training_booster=True,
    )
    return model.predict(query, raw_score=True, num_threads=1)


METHODS = {"XGBCV": xgb_predict, "HistCV": hist_predict, "LGBCV": lgb_predict}


def version_key():
    spec = {
        "xgboost": xgb.__version__,
        "xgboost_sha256": hashlib.sha256(
            Path(xgb.build_info()["libxgboost"]).read_bytes()
        ).hexdigest(),
        "fit": study.digest(Path(__file__)),
        "plan": study.digest(HERE / "bench_plan.md"),
        "development": study.inputs("development"),
        "new": study.inputs("new"),
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def warm():
    rng = np.random.default_rng(630141)
    x = rng.standard_normal((64, 6))
    y = np.arange(64) % 2
    with threadpool_limits(limits=1):
        for predictor in METHODS.values():
            z = competitors._fit(predictor, x, y, x, 123, (4, *GRID[2][1:]))
            competitors.calibration_params(z, y)


def vectors(z):
    return hashlib.sha256(np.asarray(z, dtype="<f8").tobytes()).hexdigest()


def one(job):
    meta = study.metadata(job)
    _, _, _, _, x, y, tr, te, folds, seed = job
    x, y, xt, yt = x[tr], y[tr], x[te], y[te]
    rows = []
    with threadpool_limits(limits=1):
        for name in np.random.default_rng([630948, seed]).permutation(list(METHODS)):
            fit = METHODS[name]
            start = time.perf_counter()
            if folds:
                oof, k = competitors._select(fit, GRID, x, y, folds, seed)
                after_select = time.perf_counter()
                a, b = competitors.calibration_params(oof[k], y)
                after_cal = time.perf_counter()
                z = competitors._fit(fit, x, y, xt, seed + 24576, GRID[k])
                cal = a * z + b
                end = time.perf_counter()
                cv_losses = np.mean(np.logaddexp(0.0, oof) - y * oof, axis=1)
                assert k == np.argmin(cv_losses)
                oof_hash = vectors(oof)
            else:
                after_select = after_cal = start
                z = cal = competitors._constant(y, len(xt))
                end = time.perf_counter()
                a, b, k, oof_hash = 1.0, 0.0, -1, "fallback"
                cv_losses = np.full(len(GRID), np.nan)
            rows.append(
                dict(
                    **meta,
                    model=str(name),
                    seconds=end - start,
                    inner_seconds=after_select - start,
                    calibration_seconds=after_cal - after_select,
                    final_seconds=end - after_cal,
                    choice=k,
                    slope=a,
                    intercept=b,
                    raw_hash=vectors(z),
                    cal_hash=vectors(cal),
                    oof_hash=oof_hash,
                    **{"oof" + str(j): v for j, v in enumerate(cv_losses)},
                    **study.metrics(yt, cal),
                    **{"raw_" + k: v for k, v in study.metrics(yt, z).items()},
                )
            )
    return sorted(rows, key=lambda r: r["model"])


def write(frame):
    tmp = HERE / "bench_fits.tmp.csv"
    frame.to_csv(tmp, index=False, float_format="%.17g", lineterminator="\n")
    os.replace(tmp, RAW)


def run(workers, replay):
    sig = version_key()
    jobs = {
        j[:4]: j
        for batch in ("development", "new")
        for j in study.jobs(batch)
        if j[3] == 128
    }
    assert len(jobs) == 240
    done = {}
    if RAW.exists() and not replay:
        data = study.read(RAW)
        assert set(data.signature) == {sig}
        for key, g in data.groupby(study.KEY):
            assert len(g) == len(METHODS) and set(g.model) == set(METHODS)
            assert all((g[k] == v).all() for k, v in study.metadata(jobs[key]).items())
            done[key] = g.to_dict("records")
    todo = [j for k, j in jobs.items() if k not in done]
    print("study 063", len(todo), "pending", sig, flush=True)

    def frame():
        return pd.DataFrame([row for k in jobs if k in done for row in done[k]])

    if todo:
        start = time.perf_counter()
        with ProcessPoolExecutor(workers, initializer=warm) as pool:
            futures = {pool.submit(one, j): j[:4] for j in todo}
            for f in as_completed(futures):
                key = futures[f]
                rows = f.result()
                assert len(rows) == len(METHODS) and {r["model"] for r in rows} == set(
                    METHODS
                )
                done[key] = [dict(**r, signature=sig) for r in rows]
                if len(done) % 12 == 0 or len(done) == 1:
                    if not replay:
                        write(frame())
                    print(
                        len(done),
                        "/240",
                        round(time.perf_counter() - start, 1),
                        "s",
                        flush=True,
                    )
    assert len(done) == len(jobs)
    if replay:
        actual = frame().set_index(KEY).sort_index()
        expected = study.read(RAW).set_index(KEY).sort_index()
        keep = [k for k in expected if not k.endswith("seconds")]
        pd.testing.assert_frame_equal(
            actual[keep],
            expected[keep],
            check_dtype=False,
            check_exact=False,
            atol=1.0e-11,
            rtol=1.0e-10,
        )
    print("ok", len(done) * len(METHODS), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(args.workers, args.replay)
