"""Study 062. Synthetic paired histories. Run with the regularization environment."""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, ndtri
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from prefix import MODES, PrefixBoost, shuffle

KEYS = {"pilot": 620101, "main": 620201}
ENDPOINTS = [(h, t) for h in ("sign", "linear") for t in (0.0, 0.5)]
OTHER = [(h, t) for h in ("sign", "linear") for t in (0.1, 0.25, 0.4)] + [
    ("rotate", 1.0),
    ("rotate", 2.0),
]


def dataset(key, i, shape, theta):
    def rng(j):
        return np.random.default_rng([key, i, j])

    def signal(u):
        a, b, c = u[:, :3].T
        if shape == "rotate":
            return 1.5 * (a * np.cos(c * theta) + b * np.sin(c * theta))
        return (
            1.5
            * (np.sign(a) if shape == "sign" else a)
            * np.where(b < ndtri(theta), -1.0, 1.0)
        )

    x = rng(0).standard_normal((128, 12))
    test = rng(1).standard_normal((4096, 12))
    y = (rng(2).random(128) < expit(signal(x))).astype(float)
    truth = signal(test)
    seed = int(rng(3).integers(1 << 30))
    cvseed = int(rng(4).integers(1 << 30))
    assert min(y.sum(), len(y) - y.sum()) >= 3
    folds = list(StratifiedKFold(3, shuffle=True, random_state=cvseed).split(x, y))
    return x, y, test, expit(truth), seed, cvseed, folds


def diagnostic(est, ref, seed):
    paths = est.paths_
    splits = np.stack([a.splits for a in paths])
    stats = np.stack([a.stats for a in paths])
    depth = (splits >= 0).sum(axis=2)
    positive = est.trace_[:, :, :, 2] > 0
    gate = (positive * np.arange(1, 4)).max(axis=2)
    early = np.cumprod(positive, axis=2).sum(axis=2)
    recover = gate > early
    pair = (splits == 0).any(axis=2) & (splits == 1).any(axis=2)
    if est.mode == "gate":
        assert np.array_equal(depth, gate)
    if est.mode == "early":
        assert np.array_equal(depth, early)
    if est.mode == "fb":
        assert np.array_equal(depth, (est.trace_[:, :, :, 3] > 0).sum(axis=2))
    clipped = 0
    if est.mode == "rand":
        for m, path in enumerate(ref.paths_):
            wanted = shuffle((path.splits >= 0).sum(axis=1), seed + 24576, m)
            actual = np.minimum(wanted, (est.trace_[m, :, :, 3] > 0).sum(axis=1))
            assert np.array_equal(actual, depth[m])
            clipped += int((wanted != actual).sum())
    return dict(
        **{f"d{d}": (depth == d).sum() for d in range(4)},
        depth=depth.mean(),
        recoverable=recover.sum(),
        pair=pair.sum(),
        recovered_pair=(pair & recover).sum(),
        energy=(stats[:, :, 0] ** 2).sum() / 3.0,
        halved=(stats[:, :, 3] > 0).sum(),
        zero=(stats[:, :, 0] < 1.0e-15).sum(),
        clipped=clipped,
        attempts=est.attempts_.sum(),
        blocks=(stats[:, :, 0].reshape(3, 32, 16) ** 2).mean(axis=(0, 2)),
    )


def job(args):
    phase, i, shape, theta, targets = args
    x, y, test, p, seed, cvseed, folds = dataset(KEYS[phase], i, shape, theta)
    common = {"rep": i, "shape": shape, "theta": theta, "seed": seed, "cvseed": cvseed}

    def risk(z):
        return np.mean(np.logaddexp(0.0, z) - p * z)

    rows, blocks, local = [], [], []
    for norm, sched in enumerate([None] if targets is None else [None, targets]):
        ref = None
        for tag in MODES[:2] if phase == "pilot" else MODES:
            est = PrefixBoost(mode=tag, seed=seed, targets=sched, exit_early=False).fit(
                x, y, folds=folds
            )
            assert not est.fallback_
            if tag == "gate":
                ref = est
            z = est.raw_margin(test)
            a, b = est.coef_
            info = diagnostic(est, ref, seed)
            grid = info.pop("blocks")
            if phase == "pilot":
                blocks.append(
                    dict(
                        **common, model=tag, **{f"b{j}": v for j, v in enumerate(grid)}
                    )
                )
            rows.append(
                dict(
                    **common,
                    norm=norm,
                    model=tag,
                    raw=risk(z),
                    cal=risk(a * z + b),
                    slope=a,
                    intercept=b,
                    signal=np.mean(z * (p - 0.5)),
                    **info,
                )
            )
            if tag == "gate" and norm == 0 and targets is not None:
                from local_steps import inspect_steps

                local = inspect_steps(x, y, test, p, est, common)
    return rows, blocks, local


def design(data, blocks):
    diff = data.pivot(index=["shape", "rep", "theta"], columns="model", values="cal")
    wide = (diff.gate - diff.early).unstack()
    effect = wide[0.5] - wide[0.0]
    sd = effect.groupby("shape").std()
    n = int(np.clip(32 * np.ceil((2.3 * sd.max() / 0.003) ** 2 / 32), 128, 256))
    targets = (
        blocks.groupby(["shape", "theta"])[[f"b{j}" for j in range(32)]].mean() ** 0.5
    )
    return n, sd, {k: np.repeat(v.to_numpy(), 16) for k, v in targets.iterrows()}


def save(frame, path, check):
    if check:
        pd.testing.assert_frame_equal(
            pd.read_csv(path),
            frame,
            check_dtype=False,
            check_exact=False,
            atol=2.0e-11,
            rtol=1.0e-10,
        )
    else:
        frame.to_csv(path, index=False, float_format="%.17g")
    print("verified" if check else "wrote", path.name, len(frame), flush=True)


def run(phase, workers, check):
    if phase == "pilot":
        n, cells, targets = 16, ENDPOINTS, {}
    else:
        n, sd, targets = design(
            pd.read_csv(HERE / "pilot.csv"), pd.read_csv(HERE / "pilot_grid.csv")
        )
        cells = ENDPOINTS + OTHER
        print("pilot SD", sd.to_dict(), "N", n, flush=True)
    jobs = [(phase, i, h, t, targets.get((h, t))) for i in range(n) for h, t in cells]
    rows, blocks, local = [], [], []
    start = time.perf_counter()
    # Precompile kernels before starting the process pool on Windows.
    first = job(jobs[0])
    rows.extend(first[0])
    blocks.extend(first[1])
    local.extend(first[2])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, (r, b, l) in enumerate(pool.map(job, jobs[1:]), 2):
            rows.extend(r)
            blocks.extend(b)
            local.extend(l)
            if j % 48 == 0 or j == len(jobs):
                print(j, len(jobs), round(time.perf_counter() - start, 1), flush=True)
    save(pd.DataFrame(rows), HERE / (phase + ".csv"), check)
    if phase == "pilot":
        save(pd.DataFrame(blocks), HERE / "pilot_grid.csv", check)
        n, sd, _ = design(pd.DataFrame(rows), pd.DataFrame(blocks))
        print("pilot SD", sd.to_dict(), "N", n)
    else:
        save(pd.DataFrame(local), HERE / "local.csv.gz", check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=list(KEYS))
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.phase, args.workers, args.check)
