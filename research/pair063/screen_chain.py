"""063 supplemental test. Temporal certificates on the actual PairBoost schedules."""

import argparse
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from numba import njit
from screen_kernel import constants
from screen_run import digest, read, real, save, synthetic
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from boostpaths.pair_kernel import _loss, components, score, search, train
from boostpaths.pairboost import boundaries, encode, schedule

VARIANTS = ("native", "windows", "affine", "double")


@njit(cache=True)
def move(g0, h0, g, h, dual, cumulative):
    a, b, s, c, _, err = constants(g0, h0, g, h, dual)
    cumulative[0] *= a
    cumulative[1] = a * cumulative[1] + b
    if dual and s > 0:
        scale = a * c / s
        cumulative[2] *= scale
        cumulative[3] = scale * cumulative[3] + err
    elif dual:
        # A zero old gradient gives no projection. Disable this second cache.
        cumulative[2] = 0.0


@njit(cache=True)
def selective(
    x, bins, g, h, edges, last_a, last_b, extra, dual, cumulative, cache, audit
):
    """Match the tie-sensitive sequential scan. Cache raw maxima, not selected scores."""
    p, n = x.shape
    total_g, total_h = g.sum(), h.sum()
    best = score(total_g, total_h)
    a, b, u, v = -1, -1, 0, 0
    size = bins.max()
    mg = np.zeros((p, size))
    mh = np.zeros((p, size))
    for j in range(p):
        for i in range(n):
            key = x[j, i]
            mg[j, key] += g[i]
            mh[j, key] += h[i]
        for k in range(bins[j] - 1):
            if k:
                mg[j, k] += mg[j, k - 1]
                mh[j, k] += mh[j, k - 1]
            left, lh = mg[j, k], mh[j, k]
            gain = score(left, lh) + score(total_g - left, total_h - lh)
            if gain > best + 1.0e-12:
                best, a, u = gain, j, k
    gg = np.empty((size, size))
    hh = np.empty((size, size))
    replay = last_b >= 0
    built, used = 0, 0
    violation = 0.0
    guard = 1.0e-10 * (1.0 + np.sqrt(n))
    mul, offset, mul2, offset2 = cumulative
    ok = 1.0e-6 < mul < 1.0e6 and 0.0 <= offset < 1.0e5
    ok2 = dual and 1.0e-6 < mul2 < 1.0e6 and 0.0 <= offset2 < 1.0e5
    for j in range(len(edges) + 1):
        if j < len(edges):
            c, d = edges[j, 0], edges[j, 1]
            if c == last_a and d == last_b:
                replay = False
        elif replay:
            c, d = last_a, last_b
        elif extra[0] >= 0:
            c, d = extra[0], extra[1]
        else:
            break
        used += 1
        limit = np.inf
        if ok:
            first = cache[c, d] * mul
            if np.isfinite(first) and abs(first) < 1.0e5:
                limit = first + offset
        if ok2:
            second = cache[d, c] * mul2
            if np.isfinite(second) and abs(second) < 1.0e5:
                limit = min(limit, second + offset2)
        skip = 0.0 <= limit and limit + guard < np.sqrt(best)
        if skip and not audit:
            continue
        gg.fill(0.0)
        hh.fill(0.0)
        for i in range(n):
            k, l = x[c, i], x[d, i]
            gg[k, l] += g[i]
            hh[k, l] += h[i]
        peak = 0.0
        for k in range(bins[c] - 1):
            row_g, row_h = 0.0, 0.0
            for l in range(bins[d] - 1):
                row_g += gg[k, l]
                row_h += hh[k, l]
                g0 = row_g + (gg[k - 1, l] if k else 0.0)
                h0 = row_h + (hh[k - 1, l] if k else 0.0)
                gg[k, l], hh[k, l] = g0, h0
                g1, h1 = mg[d, l] - g0, mh[d, l] - h0
                g2, h2 = mg[c, k] - g0, mh[c, k] - h0
                gain = (
                    score(g0, h0)
                    + score(g1, h1)
                    + score(g2, h2)
                    + score(total_g - mg[c, k] - g1, total_h - mh[c, k] - h1)
                )
                peak = max(gain, peak)
                if gain > best + 1.0e-12:
                    assert not skip
                    best, a, b, u, v = gain, c, d, k, l
        root = np.sqrt(peak)
        if audit:
            violation = max(violation, root - limit)
        if not skip:
            built += 1
            cache[c, d] = (root - offset) / mul if ok else np.inf
            if dual:
                cache[d, c] = (root - offset2) / mul2 if ok2 else np.inf
    return a, b, u, v, best, built, used, violation


@njit(cache=True)
def segment(
    x,
    bins,
    y,
    edges,
    extra,
    mode,
    start,
    state,
    old_g,
    old_h,
    cache,
    cumulative,
    prior,
    splits,
    values,
    trace,
    diag,
    audit,
):
    n = len(y)
    z = state
    ids = np.empty(n, np.int64)
    old = _loss(z, y)
    last_a, last_b = prior[0], prior[1]
    for t in range(start, start + 32):
        prob = 1.0 / (1.0 + np.exp(-z))
        g, h = prob - y, prob * (1.0 - prob)
        if mode == 1:
            a, b, u, v, gain, checks, used = search(
                x, bins, g, h, edges[t], last_a, last_b, extra[t], True, False
            )
            built = used
            violation = 0.0
        else:
            if t:
                move(old_g, old_h, g, h, mode == 3, cumulative)
            a, b, u, v, gain, built, used, violation = selective(
                x,
                bins,
                g,
                h,
                edges[t],
                last_a,
                last_b,
                extra[t],
                mode == 3,
                cumulative,
                cache,
                audit,
            )
            checks = 0
            old_g[:] = g
            old_h[:] = h
        splits[t, 0], splits[t, 1], splits[t, 2], splits[t, 3] = a, b, u, v
        grad = np.zeros(4)
        hess = np.zeros(4)
        for i in range(n):
            k = int(a >= 0 and x[a, i] > u) + 2 * int(b >= 0 and x[b, i] > v)
            ids[i] = k
            grad[k] += g[i]
            hess[k] += h[i]
        if b >= 0:
            main, pair = components(grad, hess)
        else:
            main, pair = -grad / (hess + 1.0), np.zeros(4)
        direction = (main + pair)[ids]
        eta = 0.04
        for back in range(41):
            trial = z + eta * direction
            loss = _loss(trial, y)
            if np.isfinite(loss) and loss <= old + 1.0e-14:
                break
            if back == 40:
                raise ValueError("Descent check failed")
            eta *= 0.5
        z, old = trial, loss
        values[t, 0], values[t, 1] = eta * main, eta * pair
        trace[t, 0] = gain
        trace[t, 1] = checks
        trace[t, 2] = used
        trace[t, 3] = eta
        trace[t, 4] = loss
        trace[t, 5] = int(b >= 0 and a == last_a and b == last_b)
        trace[t, 6] = np.sqrt(np.mean((eta * pair[ids]) ** 2))
        diag[t, 0], diag[t, 1] = built, violation
        last_a, last_b = a, b
    prior[0], prior[1] = last_a, last_b
    return z


def timed(params, mode, audit):
    x, bins, y, edges, extra, init = params
    start = perf_counter_ns()
    if not mode:
        output = train(x, bins, y, edges, extra, True, False, init, 0.04)
        return output, None, [perf_counter_ns() - start, 0, 0]
    z = np.full(len(y), init)
    buffers = (
        np.empty(len(y)),
        np.empty(len(y)),
        np.full((len(x), len(x)), np.inf) if mode != 1 else np.empty((1, 1)),
        np.array([1.0, 0.0, 1.0, 0.0]),
        np.full(2, -1, np.int64),
    )
    output = (np.zeros((128, 4), np.int64), np.zeros((128, 2, 4)), np.zeros((128, 7)))
    diag = np.zeros((128, 2))
    parts = []
    for j in range(4):
        t0 = perf_counter_ns()
        z = segment(
            x, bins, y, edges, extra, mode, 32 * j, z, *buffers, *output, diag, audit
        )
        parts.append(perf_counter_ns() - t0)
    return output, diag, [perf_counter_ns() - start, parts[0], parts[3]]


@njit(cache=True)
def reconstruct(x, init, splits, weights):
    pred = np.zeros((x.shape[1], 2))
    pred[:, 0] = init
    history = np.empty((128, x.shape[1], 2))
    for t in range(128):
        a, b, u, v = splits[t]
        for i in range(x.shape[1]):
            cell = int(a >= 0 and x[a, i] > u) + 2 * int(b >= 0 and x[b, i] > v)
            pred[i, 0] += weights[t, 0, cell]
            pred[i, 1] += weights[t, 1, cell]
        history[t] = pred
    return history


def prepared(job):
    meta, x, y, query, _ = job
    active, cuts = boundaries(x, 8)
    data = encode(x, active, cuts)
    test = encode(query, active, cuts)
    bins = np.array([len(t) + 1 for t in cuts], dtype=np.int64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    seed = (
        int(meta["seed"]) + 24576
        if meta["panel"] == "development"
        else int(
            np.random.default_rng([630735, *x.shape, meta["rep"]]).integers(1 << 30)
        )
    )
    args = []
    for m in range(3):
        edges, extra = schedule(len(active), 128, [seed, 63071, m])
        assert (edges[:, :, 0] < edges[:, :, 1]).all()
        args.append((data, bins, y, edges, extra, init))
    return (
        args,
        test,
        dict(**meta, fit_seed=seed, active=len(active), n=len(y), p=x.shape[1]),
    )


def equal(actual, reference, all_fields):
    np.testing.assert_array_equal(actual[0], reference[0])
    np.testing.assert_array_equal(actual[1], reference[1])
    keep = [0, 1, 2, 3, 4, 5, 6] if all_fields else [0, 2, 3, 4, 5, 6]
    np.testing.assert_array_equal(actual[2][:, keep], reference[2][:, keep])


def one(job, repeats):
    params, test, meta = prepared(job)
    timings = []
    results = {}
    for trial in range(repeats):
        for position in range(4):
            mode = (position + trial) % 4
            fits = [timed(p, mode, False) for p in params]
            total, early, late = np.sum([f[-1] for f in fits], axis=0)
            timings.append(
                {
                    "panel": meta["panel"],
                    "task": meta["task"],
                    "rep": meta["rep"],
                    "model": VARIANTS[mode],
                    "trial": trial,
                    "position": position,
                    "total": total,
                    "early": early,
                    "late": late,
                }
            )
            if mode not in results:
                results[mode] = fits
            else:
                for a, b in zip(results[mode], fits, strict=True):
                    equal(a[0], b[0], True)
    rows = []
    for m, p in enumerate(params):
        full = results[0][m][0]
        train_ref = reconstruct(p[0], p[-1], *full[:2])
        test_ref = reconstruct(test, p[-1], *full[:2])
        for mode in (1, 2, 3):
            current, diag, _ = results[mode][m]
            equal(current, full, mode == 1)
            np.testing.assert_array_equal(
                reconstruct(p[0], p[-1], *current[:2]), train_ref
            )
            np.testing.assert_array_equal(
                reconstruct(test, p[-1], *current[:2]), test_ref
            )
            watch, stats, _ = timed(p, mode, True)
            equal(watch, current, True)
            np.testing.assert_array_equal(stats[:, 0], diag[:, 0])
            assert stats[:, 1].max() < 1.0e-9
            used, built = full[2][:, 2], diag[:, 0]
            rows.append(
                dict(
                    **meta,
                    member=m,
                    model=VARIANTS[mode],
                    limit_error=stats[:, 1].max(),
                    output_hash=digest(*full, train_ref, test_ref),
                    used=used.sum(),
                    built=built.sum(),
                    used_first=used[:32].sum(),
                    built_first=built[:32].sum(),
                    used_last=used[-32:].sum(),
                    built_last=built[-32:].sum(),
                )
            )
    return rows, timings


def summarize(rows, times):
    key = ["panel", "task", "rep"]
    assert len(rows) == 864 and len(times) == 1536
    assert rows.groupby([*key, "member"]).output_hash.nunique().eq(1).all()
    assert rows.groupby([*key, "model"]).member.nunique().eq(3).all()
    assert (rows.used >= rows.built).all() and rows.limit_error.max() < 1.0e-9
    assert times.groupby([*key, "model"]).position.nunique().eq(4).all()
    assert times.groupby([*key, "model"]).trial.nunique().eq(4).all()
    timing = times.groupby([*key, "model"])[["total", "early", "late"]].median()
    t = rows.groupby([*key, "model"])[
        ["built", "used", "built_first", "used_first", "built_last", "used_last"]
    ].sum()
    t = t.join(timing).reset_index()
    natives = timing.xs("native", level="model").total
    windows = timing.xs("windows", level="model")
    t = t.join(natives.rename("original"), on=key)
    t = t.join(windows.add_suffix("_ref"), on=key)
    t["ms"] = t.total / 1.0e6
    t["native_speed"] = t.original / t.total
    t["speed"] = t.total_ref / t.total
    t["early_speed"] = t.early_ref / t.early
    t["late_speed"] = t.late_ref / t.late
    t["saved"] = 1 - t.built / t.used
    t["early_saved"] = 1 - t.built_first / t.used_first
    t["late_saved"] = 1 - t.built_last / t.used_last
    cols = [
        "ms",
        "native_speed",
        "speed",
        "early_speed",
        "late_speed",
        "saved",
        "early_saved",
        "late_saved",
    ]
    return t.groupby(["panel", "task", "model"])[cols].median().reset_index()


def run(action):
    if action == "check":
        tasks = summarize(read("screen_chain_rows"), read("screen_chain_time"))
        pd.testing.assert_frame_equal(
            tasks,
            read("screen_chain_tasks"),
            check_dtype=False,
            check_exact=False,
            atol=1.0e-11,
            rtol=1.0e-11,
        )
    else:
        jobs = [*real(), *synthetic()]
        one(jobs[0], 1)
        rows, times = [], []
        for i, j in enumerate(jobs):
            r, times_i = one(j, 4 if action == "build" else 1)
            rows.extend(r)
            times.extend(times_i)
            if i % 12 == 11:
                print(i + 1, flush=True)
        data = pd.DataFrame(rows)
        if action == "replay":
            pd.testing.assert_frame_equal(
                data,
                read("screen_chain_rows"),
                check_dtype=False,
                check_exact=False,
                atol=1.0e-11,
                rtol=1.0e-11,
            )
            return
        ticks = pd.DataFrame(times)
        tasks = summarize(data, ticks)
        save("screen_chain_rows", data)
        save("screen_chain_time", ticks)
        save("screen_chain_tasks", tasks)
    print(
        tasks.groupby(["panel", "model"]).median(numeric_only=True).round(4).to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "check", "replay"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.action)
