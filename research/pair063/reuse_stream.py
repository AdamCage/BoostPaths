"""063. Fused histograms to separate the cost of writing a full cache from arithmetic."""

import argparse
from hashlib import sha256
from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit
from reuse import Fit, best_split, codes, derivatives, fit, prepare, update
from reuse_study import HERE, jobs, warm
from threadpoolctl import threadpool_limits

NAMES = ("exact", "fixed", "fixed_delta")
KEY = ["task", "n", "rep", "mode"]


@njit(cache=True)
def stream(mask, lens, current, hist, idx, diff, changed, delta):
    cache = np.empty((64, 2), np.int32)
    best, win, row, col = -np.inf, -1, -1, -1
    for k in range(len(mask)):
        if delta:
            for j in range(changed):
                cell = mask[k, idx[j]]
                hist[k, cell, 0] += diff[j, 0]
                hist[k, cell, 1] += diff[j, 1]
            cache[:, :] = hist[k]
        else:
            cache.fill(0)
            for i in range(len(current)):
                cell = mask[k, i]
                cache[cell, 0] += current[i, 0]
                cache[cell, 1] += current[i, 1]
        score, r, c = best_split(cache, lens[k, 0], lens[k, 1], 1.0 / 15.0, 0.25 / 15.0)
        if score > best:
            best, win, row, col = score, k, r, c
    return best, win, row, col


def fused(x, y, mode, seed, trees=128):
    start = perf_counter()
    x = np.ascontiguousarray(x, dtype=float)
    y = np.ascontiguousarray(y, dtype=float)
    if (
        mode not in ("fixed", "fixed_delta")
        or x.ndim != 2
        or len(y) == 0
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isin(y, [0.0, 1.0]).all()
        or trees < 1
    ):
        raise ValueError("Check training data, rounds and search mode")
    n = len(x)
    if n * 15 > np.iinfo(np.int32).max:
        raise ValueError("32-bit histogram capacity exceeded")
    borders, pairs, lens, mask = prepare(x)
    init = float(np.log((y.sum() + 0.5) / (n - y.sum() + 0.5)))
    z = np.full(n, init)
    g, h = np.empty(n), np.empty(n)
    elapsed = np.empty(trees)
    changed = np.zeros(trees, np.int64)
    scanned = np.zeros(trees, np.int64)
    cols = np.empty((trees, 2), np.int64)
    cuts = np.empty((trees, 2))
    leaves = np.zeros((trees, 4))
    scores = np.empty(trees)
    delta = mode == "fixed_delta"
    rng = np.random.default_rng([630702, seed])
    offset = rng.random((n, 2))
    hist = np.zeros((len(pairs) if delta else 0, 64, 2), np.int32)
    previous = np.zeros((n, 2), np.int32)
    idx = np.empty(n, np.int64)
    diff = np.empty_like(previous)
    for t in range(trees):
        derivatives(z, y, g, h)
        changed[t] = codes(g, h, y, 15, offset, previous, idx, diff, delta)
        score, k, r, c = stream(
            mask, lens, previous, hist, idx, diff, changed[t], delta
        )
        if k < 0:
            raise RuntimeError("All candidate pairs excluded")
        scores[t] = score
        a, b = pairs[k]
        cols[t] = a, b
        cuts[t] = borders[a, r], borders[b, c]
        update(z, leaves[t], g, h, mask[k], r, c)
        elapsed[t] = perf_counter() - start
    return Fit(
        init,
        cols,
        cuts,
        leaves,
        elapsed,
        changed,
        scanned,
        len(pairs),
        scores,
        z,
        mask.nbytes + hist.nbytes,
    )


def collect(replay):
    warm()
    x = np.random.default_rng(42).standard_normal((64, 8))
    for mode in NAMES[1:]:
        fused(x, np.arange(64) % 2, mode, 42, trees=2)
    rows = []
    for j, (meta, x, y, _, _) in enumerate(jobs()):
        panel, task, n, rep, seed = meta
        if panel != "real":
            continue
        rng = np.random.default_rng([630710, j])
        for r in range(1 if replay else 5):
            for m in rng.permutation(NAMES):
                obj = fit(x, y, m, seed=seed) if m == "exact" else fused(x, y, m, seed)
                sha = sha256()
                for v in (obj.columns, obj.cuts, obj.leaves):
                    sha.update(v.tobytes())
                rows.append(
                    {
                        "task": task,
                        "n": n,
                        "rep": rep,
                        "mode": m,
                        "trial": r,
                        "seconds": obj.elapsed[-1],
                        "model_sha256": sha.hexdigest(),
                        "cache_bytes": obj.cached_bytes,
                    }
                )
        if (j + 1) % 4 == 0:
            print(j + 1, task, flush=True)
    records = pd.DataFrame(rows)
    check(records, 1 if replay else 5)
    return records


def check(records, repeats):
    baseline = pd.read_csv(HERE / "reuse_runs.csv")
    baseline = baseline[(baseline.panel == "real") & baseline["mode"].isin(NAMES)]
    assert (
        len(records) == 52 * 3 * repeats
        and not records.duplicated([*KEY, "trial"]).any()
    )
    assert set(records.trial) == set(range(repeats))
    assert np.isfinite(records.seconds).all() and (records.seconds > 0).all()
    full = records.merge(baseline, on=KEY, validate="many_to_one")
    assert len(full) == len(records)
    assert (full.model_sha256_x == full.model_sha256_y).all()
    assert (records.groupby(KEY).size() == repeats).all()


def summarize(records):
    med = records.groupby(KEY).seconds.median().unstack()
    med.columns.name = None  # CSV stores labels, not the name of their axis.
    med["speed_q"] = med.fixed / med.fixed_delta
    med["speed_exact"] = med.exact / med.fixed_delta
    return med.groupby(["task", "n"]).median().reset_index()


def run(action):
    if action != "check":
        measured = collect(action == "replay")
        if action == "run":
            measured.to_csv(
                HERE / "reuse_stream_runs.csv", index=False, float_format="%.17g"
            )
    records = pd.read_csv(HERE / "reuse_stream_runs.csv")
    check(records, 5)
    task = summarize(records)
    if action == "run":
        task.to_csv(HERE / "reuse_stream_tasks.csv", index=False, float_format="%.17g")
    pd.testing.assert_frame_equal(
        task,
        pd.read_csv(HERE / "reuse_stream_tasks.csv"),
        check_dtype=False,
        check_exact=False,
        atol=1.0e-12,
        rtol=1.0e-10,
    )
    print(task.groupby("n").median(numeric_only=True).to_string())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("run", "check", "replay"), default="check", nargs="?"
    )
    with threadpool_limits(limits=1):
        run(parser.parse_args().action)
