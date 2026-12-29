"""063. Fresh budget restarts, one CPU process at controlled background load."""

import argparse
import ctypes
import os
import time

import numpy as np
import pandas as pd
from bench_fit import (
    GRID,
    HERE,
    competitors,
    hist_predict,
    lgb,
    study,
    threadpool_limits,
    vectors,
    xgb_predict,
)
from sklearn.model_selection import StratifiedKFold

from boostpaths.pairboost import features, gate_paths, oof, paths, raw_weights

BUDGETS = (8, 16, 32, 64, 128)
GROUPS = ("Light", "Cat", "Hist", "XGB", "Joint+Pair", "PairGate")
N_TRIALS = 3
DEST = HERE / "bench_curve.csv"


def times():
    if os.name != "nt":
        raise RuntimeError(
            "The timed harness measures Windows system load via GetSystemTimes"
        )
    idle = ctypes.c_ulonglong()
    kernel = ctypes.c_ulonglong()
    user = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    ):
        raise ctypes.WinError()
    return idle.value, kernel.value + user.value


def load(t0):
    idle, total = times()
    return 100.0 * (1.0 - (idle - t0[0]) / (total - t0[1]))


def loss(y, z):
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def light(x, y, xt, seed, config):
    params = {
        "objective": "binary",
        "max_depth": -1,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "boosting_type": "gbdt",
        "extra_trees": False,
        "learning_rate": 0.1,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": 1,
        "verbosity": -1,
        "seed": int(seed),
    }
    model = lgb.train(
        params,
        lgb.Dataset(x, label=y),
        num_boost_round=config,
        keep_training_booster=True,
    )
    return model.predict(xt, raw_score=True, num_threads=1)


def model_for(name, rounds):
    if name == "Light":
        return light, rounds
    if name == "Cat":
        return competitors._cat, {
            "depth": 6,
            "learning_rate": 0.1,
            "iterations": rounds,
        }
    if name in {"Hist", "XGB"}:
        return (hist_predict if name == "Hist" else xgb_predict), (rounds, *GRID[0][1:])
    raise ValueError(name)


def inner(name, x, y, folds, seed, rounds):
    if name in ("Joint+Pair", "PairGate"):
        anchored = name == "PairGate"
        coef = oof(x, y, folds, seed, rounds=rounds, anchor=anchored)
        return {
            k: coef @ raw_weights(k)[:3]
            for k in (("PairGate",) if anchored else ("Joint", "Pair"))
        }
    predictor, config = model_for(name, rounds)
    z = np.empty(len(y))
    for k, (a, v) in enumerate(folds):
        z[v] = competitors._fit(predictor, x[a], y[a], x[v], seed + 8192 * k, config)
    return {name: z}


def full(name, x, y, test, seed, rounds):
    seed += 24576
    if name in ("Joint+Pair", "PairGate"):
        anchored = name == "PairGate"
        pair = paths(x, y, seed, rounds=rounds)
        anchor = gate_paths(x, y, seed) if anchored else None
        coef = features(pair, anchor, test)
        return {
            k: coef @ raw_weights(k)[:3]
            for k in (("PairGate",) if anchored else ("Joint", "Pair"))
        }
    predictor, config = model_for(name, rounds)
    return {name: competitors._fit(predictor, x, y, test, seed, config)}


def timed(name, x, y, test, folds, seed, rounds):
    t0 = time.perf_counter()
    z = inner(name, x, y, folds, seed, rounds)
    cvloss = {k: loss(y, v) for k, v in z.items()}
    t1 = time.perf_counter()
    u = full(name, x, y, test, seed, rounds)
    t2 = time.perf_counter()
    return [
        {
            "model": k,
            "oof_loss": cvloss[k],
            "cv_seconds": t1 - t0,
            "final_seconds": t2 - t1,
            "oof_hash": vectors(z[k]),
            "raw_hash": vectors(u[k]),
            "pred": u[k],
        }
        for k in z
    ]


def warm():
    rng = np.random.default_rng(630340)
    x = rng.normal(size=(128, 10))
    y = np.arange(128, dtype=float) % 2.0
    folds = list(StratifiedKFold(3, shuffle=True, random_state=630340).split(x, y))
    for name in GROUPS:
        timed(name, x, y, x, folds, 19, 8)
    timed("PairGate", np.sign(x), y, np.sign(x), folds, 19, 8)


def capture(job, trial, rng, baseline_load):
    meta = study.metadata(job)
    _, _, _, _, x, y, tr, te, folds, seed = job
    x, y, test, yt = (
        np.asarray(x[tr], float),
        np.asarray(y[tr], float),
        np.asarray(x[te], float),
        y[te],
    )
    z = np.empty(len(y))
    for a, v in folds:
        z[v] = competitors._constant(y[a], len(v))
    base = loss(y, z)
    rows = []
    start = times()
    for rounds in BUDGETS:
        for i, name in enumerate(rng.permutation(GROUPS)):
            fitted = timed(str(name), x, y, test, folds, seed, rounds)
            for record in fitted:
                raw_loss = loss(yt, record.pop("pred"))
                rows.append(
                    dict(
                        **meta,
                        trial=trial,
                        order=i,
                        rounds=rounds,
                        L0=base,
                        raw_loss=raw_loss,
                        **record,
                    )
                )
    cpu = load(start)
    for row in rows:
        row.update(initial_cpu=baseline_load, cycle_cpu=cpu)
    return rows


def run(replay, shared):
    expected = study.read(HERE.parent / "gate062" / "dev_timing.csv")
    order = expected[["task", "repeat"]].drop_duplicates()
    cases = {j[1:3]: j for j in study.jobs("development") if j[-2]}
    jobs = [cases[key] for key in order.itertuples(index=False, name=None)]
    assert len(jobs) == 14
    rng = np.random.default_rng(630803)
    rows = []
    with threadpool_limits(limits=1):
        warm()
        start = times()
        time.sleep(2.0)
        baseline = load(start)
        print("initial CPU", baseline, flush=True)
        if baseline >= 20.0 and not shared:
            raise RuntimeError("Background load exceeds controlled benchmark criterion")
        start = time.perf_counter()
        for trial in range(N_TRIALS):
            for i in rng.permutation(len(jobs)):
                job = jobs[i]
                records = capture(job, trial, rng, baseline)
                rows.extend(records)
                print(
                    trial,
                    job[1],
                    round(records[0]["cycle_cpu"], 1),
                    "%",
                    round(time.perf_counter() - start, 1),
                    "s",
                    flush=True,
                )
    frame = pd.DataFrame(rows)
    assert len(frame) == 14 * 3 * 5 * 7
    if replay:
        expected = study.read(DEST)
        keep = [k for k in frame if not k.endswith(("_cpu", "_seconds"))]
        pd.testing.assert_frame_equal(
            frame[keep],
            expected[keep],
            check_dtype=False,
            check_exact=False,
            atol=1.0e-11,
            rtol=1.0e-10,
        )
    else:
        frame.to_csv(DEST, index=False, float_format="%.17g", lineterminator="\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--shared",
        action="store_true",
        help="Exploratory run on shared CPU, outside the quiet criterion",
    )
    args = parser.parse_args()
    run(args.replay, args.shared)
