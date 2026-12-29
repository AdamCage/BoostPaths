"""063. Frozen procedures on additional seeds of the two known panels."""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from study063 import (
    HERE,
    _margin,
    calibrate,
    calibration_params,
    evaluate,
    real,
    save,
    study,
)

from boostpaths.maxbias import MaxBiasBoost

sys.path.insert(0, str(HERE.parent / "gate062"))
from dev_controls import fallback, margins, ref, score


def jobs(repeats=range(6)):
    rank = 0
    for i, batch in enumerate(["development", "new"]):
        db = {j[1]: j for j in study.jobs(batch) if j[3] == 128 and j[2] == 0}
        assert len(db) == (42 if i == 0 else 12)
        for k, name in enumerate(sorted(db)):
            panel, _, _, _, x, y, *_ = db[name]
            for r in repeats:
                perm = np.random.default_rng([630611, i, k, r]).permutation(len(y))
                tr, te = perm[:128], perm[128:]
                code = 6 * rank + r
                folds = []
                if np.bincount(y[tr], minlength=2).min() >= 3:
                    folds = list(
                        StratifiedKFold(
                            3, shuffle=True, random_state=630611000 + code
                        ).split(x[tr], y[tr])
                    )
                yield (
                    panel,
                    name,
                    r,
                    128,
                    x,
                    y,
                    tr,
                    te,
                    folds,
                    1630000000 + 32768 * code,
                )
            rank += 1


def cat(job):
    meta, x, y, test, yt, folds, seed = real(job)
    if not folds:
        return fallback(meta, ["CatCVx3"], y, yt)[0]
    start = time.perf_counter()
    cv = np.stack([margins(x, y, None, folds, seed, c, False)[0] for c in ref.CAT_GRID])
    choice = int(np.argmin(np.mean(np.logaddexp(0.0, cv) - cv * y, axis=1)))
    cfg = ref.CAT_GRID[choice]
    inner = np.mean(
        [cv[choice]]
        + [margins(x, y, None, folds, seed + m, cfg, False)[0] for m in (1, 2)],
        axis=0,
    )
    full = np.mean(
        [margins(x, y, test, folds, seed + m, cfg, True)[0] for m in range(3)], axis=0
    )
    a, b = calibration_params(inner, y)
    return score(
        meta,
        "CatCVx3",
        yt,
        full,
        a * full + b,
        a,
        b,
        time.perf_counter() - start,
        choice=choice,
    )


def compare(job):
    results, _ = evaluate(job)
    meta, x, y, test, yt, folds, seed = real(job)

    def add(name, z, raw, c, elapsed):
        results.append(
            dict(
                **meta,
                model=name,
                **study.metrics(yt, z),
                **{"raw_" + k: v for k, v in study.metrics(yt, raw).items()},
                g=c[0],
                a=c[1],
                i=0.0,
                offset=c[2],
                seconds=elapsed,
            )
        )

    if not folds:
        for label in ("ShortGate", "DoubleGate", "Gate6"):
            results.append({**results[0], "model": label})
        return results

    def anchor(rounds, s):
        start = time.perf_counter()
        estimator = MaxBiasBoost(mode="gate", rounds=rounds)
        oof = np.full(len(y), np.nan)
        for k, (a, v) in enumerate(folds):
            oof[v] = _margin(estimator._run(x[a], y[a], s + 8192 * k)[0], x[v])
        full = _margin(estimator._run(x, y, s + 24576)[0], test)
        return oof, full, time.perf_counter() - start

    u, z, t = anchor(512, seed)
    for count, name in ((128, "ShortGate"), (512, "DoubleGate")):
        v, w, duration = anchor(count, seed + 50000000)
        start = time.perf_counter()
        g, a, _, b = calibrate(np.column_stack([u, v, np.zeros(len(y))]), y, "Tied")
        add(
            name,
            g * z + a * w + b,
            0.75 * z + 0.25 * w,
            [g, a, b],
            t + duration + time.perf_counter() - start,
        )
        if count == 512:
            start = time.perf_counter()
            c, b = calibration_params((u + v) / 2.0, y)
            add(
                "Gate6",
                c * (z + w) / 2.0 + b,
                (z + w) / 2.0,
                [c / 2.0, c / 2.0, b],
                t + duration + time.perf_counter() - start,
            )
    return results


def main(batch, workers, check):
    cases = list(jobs())
    if batch == "extra":
        data = compare(cases[0])
        with ProcessPoolExecutor(workers) as pool:
            for i, rows in enumerate(pool.map(compare, cases[1:]), 2):
                data.extend(rows)
                if i % 54 == 0:
                    print(i, len(cases), flush=True)
        save(batch, pd.DataFrame(data), check)
    else:
        cases = [j for j in cases if j[2] < 2]
        order = study.read(HERE.parent / "gate062" / "dev_time.csv")
        assert "CatCVx3" in set(order.model)
        cases.sort(key=lambda j: -j[4].shape[1])
        out = HERE / "extra_cat.csv"
        rows = []
        if out.exists() and not check:
            rows = pd.read_csv(out).to_dict("records")
        done = {(z["panel"], z["task"], z["repeat"]) for z in rows}
        assert len(rows) == len(done) and done.issubset({j[:3] for j in cases})
        start = time.perf_counter()
        with ProcessPoolExecutor(workers) as pool:
            work = [pool.submit(cat, j) for j in cases if j[:3] not in done]
            for future in as_completed(work):
                rows.append(future.result())
                if len(rows) % 6 == 0:
                    print(
                        len(rows),
                        len(cases),
                        round(time.perf_counter() - start, 1),
                        flush=True,
                    )
                    if not check:
                        pd.DataFrame(rows).to_csv(
                            out, index=False, float_format="%.17g"
                        )
        assert len(rows) == 108
        save(
            "extra_cat",
            pd.DataFrame(rows)
            .sort_values(["panel", "task", "repeat"])
            .reset_index(drop=True),
            check,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", choices=["extra", "cat"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    main(args.batch, args.workers, args.check)
