"""063. Fixed second synthetic series with three external tree implementations."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from bench_fit import GRID, competitors, lgb_predict, threadpool_limits, xgb_predict
from study063 import LAWS, calibration_params, evaluate, metrics, save, synthetic

SHORT = (GRID[0], GRID[2])
CAT = (
    {"depth": 2, "learning_rate": 0.04, "iterations": 128},
    {"depth": 3, "learning_rate": 0.06, "iterations": 128},
)


def job(case):
    meta, x, y, test, yt, folds, seed = synthetic(*case)
    records = []
    with threadpool_limits(limits=1):
        for row in evaluate(case)[0]:
            records.append(
                {
                    **meta,
                    **{k: row[k] for k in ("model", "loss", "raw_loss")},
                    "choice": -1,
                }
            )
        for name, algorithm, configs in (
            ("Cat2", competitors._cat, CAT),
            ("XGB2", xgb_predict, SHORT),
            ("LGB2", lgb_predict, SHORT),
        ):
            oof, idx = competitors._select(algorithm, configs, x, y, folds, seed)
            a, b = calibration_params(oof[idx], y)
            z = competitors._fit(algorithm, x, y, test, seed + 24576, configs[idx])
            records.append(
                dict(
                    **meta,
                    model=name,
                    raw_loss=metrics(yt, z, True)["loss"],
                    loss=metrics(yt, a * z + b, True)["loss"],
                    choice=idx,
                )
            )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    jobs = [(128, p, r, h) for r in range(1000, 1032) for p in (12, 48) for h in LAWS]
    data = job(jobs[0])
    with ProcessPoolExecutor(args.workers) as pool:
        for i, rec in enumerate(pool.map(job, jobs[1:]), 2):
            data.extend(rec)
            if i % 48 == 0:
                print(i, len(jobs), flush=True)
    save("transfer", pd.DataFrame(data), args.check)
