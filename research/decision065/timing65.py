"""Prespecified synthetic interventions on permission runs and replay slots, 065."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

# Imports the synthetic generator and limits native libraries before NumPy loads.
import mech_run as mech
import numpy as np
import pandas as pd

from boostpaths import decisionpair as dp
from boostpaths.decision_kernel import paths_local
from boostpaths.pair_kernel import train
from boostpaths.pairboost import PairPath, encode, schedule

HERE = Path(__file__).resolve().parent
ROWS = HERE / "timing_rows.csv"
REPS = range(7200, 7392)
LAWS = ("shift", "xor", "switch", "noise")
SIZES = (64, 128)
MODELS = ("Auto", "Blocks0", "Blocks1", "Delay")


def runs(mask):
    boundaries = np.diff(np.r_[0, mask.astype(int), 0])
    return np.flatnonzero(boundaries == -1) - np.flatnonzero(boundaries == 1)


def blocks(auto, seed, j):
    """Uniform placement of the ordered runs, retaining a gap between runs."""
    fixed = np.zeros_like(auto)
    for m, mask in enumerate(auto):
        lengths = runs(mask)
        if lengths.size:
            rng = np.random.default_rng([seed, 657211, j, m])
            bars = np.sort(
                rng.choice(128 - int(mask.sum()), size=len(lengths), replace=False)
            )
            starts = 1 + bars + np.r_[0, np.cumsum(lengths[:-1])]
            for a, n in zip(starts, lengths, strict=True):
                fixed[m, a : a + n] = True
        assert not fixed[m, 0] and np.array_equal(lengths, runs(fixed[m]))
    return fixed


def delay(edges, spare, original):
    """Move repeat proposals later using disjoint swaps with ordinary extra slots."""
    p = edges.shape[1] + 1
    seen = np.zeros((len(edges), p * p), dtype=bool)
    seen[np.arange(len(edges))[:, None], edges[:, :, 0] * p + edges[:, :, 1]] = True
    actual = original.trace[:, 9].astype(bool)
    assert not actual[0]
    t = np.flatnonzero(actual)
    before = spare.copy()
    before[t] = original.splits[t - 1, :2]
    packed = before[:, 0] * p + before[:, 1]
    busy = actual.copy()
    after = before.copy()
    n = target = total = 0
    for a in t:
        for b in range(a + 8, min(a + 25, len(edges))):
            if (
                busy[b]
                or packed[a] == packed[b]
                or seen[b, packed[a]]
                or seen[a, packed[b]]
            ):
                continue
            busy[b] = True
            after[a], after[b] = before[b], before[a]
            n += 1
            total += b - a
            target += int(packed[a] == 1)
            break
    new = after[:, 0] * p + after[:, 1]
    assert np.array_equal(np.sort(packed), np.sort(new))
    assert np.all(after[0] == -1) and np.all(after[1:, 0] >= 0)
    assert np.all(after[1:, 0] < after[1:, 1])
    assert not seen[np.arange(1, len(edges)), new[1:]].any()
    assert not seen[np.arange(1, len(edges)), packed[1:]].any()
    assert np.count_nonzero(new != packed) == 2 * n
    return before, after, np.array([n, target, total])


def delayed_paths(x, y, seed, auto, check):
    native = auto[0]
    data = encode(x, native.active, native.cuts)
    widths = np.array([len(c) + 1 for c in native.cuts], dtype=np.int64)
    assert np.all(widths == 8) and np.array_equal(native.active, np.arange(128))
    pair = []
    counts = np.zeros(3, dtype=np.int64)
    for m, original in enumerate(auto):
        edges, spare = schedule(128, 128, [seed, 63071, m])
        before, after, info = delay(edges, spare, original)
        counts += info
        # The supplied proposal is always searched last, with no endogenous repeat.
        args = (False, False, native.init, 0.04)
        if check:
            splits, values, trace = train(data, widths, y, edges, before, *args)
            np.testing.assert_array_equal(splits, original.splits)
            np.testing.assert_allclose(values, original.values, rtol=0, atol=1.0e-14)
            np.testing.assert_allclose(
                trace, original.trace[:, :7], rtol=0, atol=1.0e-14
            )
        fit = train(data, widths, y, edges, after, *args)
        if not info[0]:
            np.testing.assert_array_equal(fit[0], original.splits)
            np.testing.assert_array_equal(fit[1], original.values)
        pair.append(PairPath(native.active, native.cuts, native.init, *fit))
    return pair, counts


def fit_paths(x, y, seed, check):
    auto = paths_local(x, y, seed)
    mask = mech.bits(auto, 8)
    delayed, counts = delayed_paths(x, y, seed, auto, check)
    paths = {"Auto": auto, "Delay": delayed}
    for j in (0, 1):
        fixed = blocks(mask, seed, j)
        new = paths_local(x, y, seed, fixed=fixed)
        assert np.array_equal(fixed, mech.bits(new, 8))
        paths[f"Blocks{j}"] = new
    for pair in paths.values():
        for path, ref in zip(pair, auto, strict=True):
            assert path.trace[:, 2].sum() == 128 * 128 - 1
            assert np.array_equal(path.trace[:, 1:3], ref.trace[:, 1:3])
    return paths, counts


def one(job):
    r, n, law = job
    x, y, test, truth, seed, folds = mech.generate((r, n, 128, law), stream=630301)
    check = r == REPS.start
    oof = {k: np.full((n, 5), np.nan) for k in MODELS}
    total = np.zeros(3, dtype=np.int64)
    for k, (a, v) in enumerate([*folds, (np.arange(n), None)]):
        query = test if v is None else x[v]
        sub = seed + 8192 * k
        prior = dp.baseline(y[a])
        common = dp.base_columns(dp.fit_base(x[a], y[a], sub, "off"), query, prior)
        paths, counts = fit_paths(x[a], y[a], sub, check)
        total += counts
        cols = {}
        for model, pair in paths.items():
            z = common.copy()
            z[:, 2:4] = dp.pair_parts(pair, query)
            z[:, 2] -= prior
            cols[model] = z
            if v is not None:
                oof[model][v] = z
    rows = []
    for name in MODELS:
        assert np.isfinite(oof[name]).all()
        _, rho, _, w = mech.coefficients(oof[name], y, name)
        logits = dp.mix(cols[name], rho) @ w[:-1] + w[-1]
        assert np.isfinite(logits).all()
        info = mech.trajectory(paths[name], "iid")
        api_error = np.nan
        if name == "Auto" and check:
            api_error = mech.api_check(
                name, x, y, seed, folds, test, logits, w, rho, info
            )
        if name == "Delay":
            # A static list of extra proposals has no endogenous replay flag.
            info = {k: value if k == "wins01" else np.nan for k, value in info.items()}
        rows.append(
            {
                "repeat": r,
                "B": n,
                "law": law,
                "model": name,
                "seed": seed,
                "loss": mech.loss(truth, logits),
                "rho": rho,
                "pair": w[2],
                **info,
                "swapped": counts[0],
                "swapped01": counts[1],
                "sum_lag": counts[2],
                "swapped_all_fits": total[0],
                "api_error": api_error,
            }
        )
    return rows


def run(args):
    reps = (REPS.start, REPS.stop - 1) if args.action == "check" else REPS
    jobs = list(product(reps, SIZES, LAWS))
    start = perf_counter()
    rows = one(jobs[0])
    print("first", round(perf_counter() - start, 1), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, batch in enumerate(pool.map(one, jobs[1:]), 2):
            rows.extend(batch)
            if i % 64 == 0:
                print(i, len(jobs), round(perf_counter() - start, 1), flush=True)
    data = pd.DataFrame(rows)
    assert len(data) == len(jobs) * len(MODELS)
    if args.action == "build":
        data.to_csv(ROWS, index=False, float_format="%.17g")
    else:
        saved = pd.read_csv(ROWS)
        pd.testing.assert_frame_equal(
            data,
            saved[saved["repeat"].isin(reps)].reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            atol=2e-10,
            rtol=1e-10,
        )
    print("verified", len(data), round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "check", "replay"))
    cli.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    run(cli.parse_args())
