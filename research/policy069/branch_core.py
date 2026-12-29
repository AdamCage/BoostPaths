"""Single-slot perturbations on one common Fresh trajectory."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / "policy069" / "branch"
for _lib in ("OMP", "OPENBLAS", "MKL", "NUMBA", "NUMEXPR", "VECLIB"):
    os.environ[_lib + "_NUM_THREADS"] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(OUT / "cache")
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.parent / "signal066")]

import numpy as np
from numba import njit

from boostpaths.pair_kernel import predict, train
from boostpaths.pairboost import boundaries, encode, schedule
from boostpaths.signalpair import calibration, inner_fit

HORIZONS = (1, 4, 16)
N_SLOTS = 32


@njit(cache=False)
def states(data, start, splits, values):
    """Match pair_kernel.predict addition order while caching each prefix."""
    out = np.empty((len(splits) + 1, len(start), 2))
    out[0] = start
    for j in range(len(splits)):
        a, b, u, v = splits[j]
        for i in range(len(start)):
            k = int(a >= 0 and data[a, i] > u) + 2 * int(b >= 0 and data[b, i] > v)
            for part in range(2):
                out[j + 1, i, part] = out[j, i, part] + values[j, part, k]
    return out


def loss(y, z):
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def pair_id(features, a, b):
    return (int(features[a]), int(features[b])) if b >= 0 else (-1, -1)


def experiment(sample, truth, verify=False):
    """One trajectory and its paired interventions. No use of outer labels in search."""
    x, y, test, yt, folds, seed = sample
    base = {"seed": seed, "p": x.shape[1], "held": len(yt), "skip": int(not len(folds))}
    if not len(folds):
        return base, []
    y = np.ascontiguousarray(y, dtype=np.float64)
    cv, gains = inner_fit(x, y, seed, folds, "auto")
    weights = calibration(y, cv)[1]
    enabled = bool(np.max(weights) > 0)
    approved = {key for key, h in gains.items() if h > np.log(2.0)}
    features, cuts = boundaries(x, 8)
    data = encode(x, features, cuts)
    full = np.column_stack((data, encode(test, features, cuts)))
    width = np.array([len(c) + 1 for c in cuts], np.int64)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    edges, spare = schedule(len(features), 128, [seed + 24576, 63071, 0])
    args = (data, width, y, edges)
    fs, fv, ft = train(*args, spare, False, False, init, 0.04)
    start = np.zeros((full.shape[1], 2))
    start[:, 0] = init
    prefix = states(full, start, fs, fv)
    assert np.array_equal(prefix[-1], predict(full, init, fs, fv))
    pairs = [pair_id(features, a, b) for a, b in fs[:, :2]]
    base.update(
        active_width=len(features),
        approved_count=len(approved),
        active=int(enabled),
        truth=int(truth is not None),
        true_nominated=int(truth in gains),
        true_approved=int(truth in approved),
        true_won=int(truth in pairs),
        true_wins=pairs.count(truth),
        true_joint=int(truth in approved and truth in pairs and enabled),
    )
    moments = np.sort(
        np.random.default_rng([690733, seed]).permutation(np.arange(1, 113))[:N_SLOTS]
    )
    rows = []
    for t in moments:
        a, b = fs[t - 1, :2]
        prev = pairs[t - 1]
        exists = bool(b >= 0)
        planned = exists and bool(np.any((edges[t, :, 0] == a) & (edges[t, :, 1] == b)))
        same = exists and (a, b) == tuple(spare[t])
        if not exists:
            slot = "single"
        elif planned:
            slot = "planned"
        elif spare[t, 0] < 0:
            slot = "missing"
        elif same:
            slot = "same"
        else:
            slot = "different"
        end = t + HORIZONS[-1]
        moved = slot == "different"
        # Replay the prefix with the original implementation. Only extra[t] may differ.
        if moved or same:
            altered = spare[:end].copy()
            altered[t] = a, b
            rs, rv, rt = train(
                data, width, y, edges[:end], altered, False, False, init, 0.04
            )
            assert np.array_equal(fs[:t], rs[:t]) and np.array_equal(fv[:t], rv[:t])
            assert np.array_equal(ft[:t], rt[:t])
            if same:
                assert np.array_equal(rs, fs[:end]) and np.array_equal(rv, fv[:end])
        else:
            rs, rv, rt = fs[:end], fv[:end], ft[:end]
        if verify:
            mask = np.zeros(end, dtype=bool)
            mask[t] = True
            ss, vv, tt = train(
                data,
                width,
                y,
                edges[:end],
                spare[:end],
                True,
                False,
                init,
                0.04,
                True,
                mask,
            )
            assert (
                np.array_equal(ss, rs)
                and np.array_equal(vv, rv)
                and np.array_equal(tt[:, :7], rt)
            )
        changed = not np.array_equal(fs[t], rs[t])
        if not changed:
            assert np.array_equal(rs, fs[:end]) and np.array_equal(rv, fv[:end])
        assert moved or not changed
        repeated = exists and (a, b) == tuple(rs[t, :2])
        lost_fresh = moved and tuple(spare[t]) == tuple(fs[t, :2])
        # A retained winner bounds the regularized split score, not the
        # exact difference of two shrunken logistic losses.
        if not lost_fresh:
            assert rt[t, 0] >= ft[t, 0] - 1e-12
        assert max(ft[t, 4], rt[t, 4]) <= ft[t - 1, 4] + 1e-14
        if changed:
            assert repeated or lost_fresh
        path = (
            states(full, prefix[t], rs[t:], rv[t:]) if changed else prefix[t : end + 1]
        )
        if verify:
            assert np.array_equal(path[-1], predict(full, init, rs, rv))
        row = {
            "t": t,
            "slot": slot,
            "approved": int(prev in approved),
            "known": int(prev == truth),
            "switched": int(changed),
            "repeated": int(repeated),
            "displaced": int(lost_fresh),
        }
        for h in HORIZONS:
            f = prefix[t + h].sum(axis=1)
            r = path[h].sum(axis=1)
            n = len(y)
            if not changed:
                assert np.array_equal(f, r)
            assert abs(loss(y, r[:n]) - rt[t + h - 1, 4]) < 1e-10
            assert abs(loss(y, f[:n]) - ft[t + h - 1, 4]) < 1e-10
            diff = r[n:] - f[n:]
            row.update(
                {
                    f"train{h}": loss(y, r[:n]) - loss(y, f[:n]),
                    f"test{h}": loss(yt, r[n:]) - loss(yt, f[n:]),
                    f"rms{h}": float(np.sqrt(np.mean(diff * diff))),
                    f"max{h}": float(np.max(np.abs(diff))),
                }
            )
        rows.append(row)
    return base, rows
