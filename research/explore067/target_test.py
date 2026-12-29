"""067. Reference split enumeration, fold nominations, and replay of all 16 policies."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src"), str(HERE.parent / "signal066")]

import numpy as np
import target67 as target

from boostpaths.decision_kernel import paths_local

MODES = tuple(product(("term", "local"), (0, 2, 8, 24), ("soft", "full")))
ATOL = 2e-11


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=ATOL)


def cuts(col):
    """Empirical octiles from ranks of distinct breaks, favoring the lower rank."""
    values = sorted(set(col))
    if len(values) < 2:
        return []
    idx = list(range(len(values) - 1))
    if len(values) > 8:
        ranks = [int(np.count_nonzero(col <= v)) for v in values[:-1]]
        idx = sorted(
            {
                min(idx, key=lambda k, q=q: abs(8 * ranks[k] - q * len(col)))
                for q in range(1, 8)
            }
        )
    out = []
    for i in idx:
        a, b = values[i : i + 2]
        split = a / 2 + b / 2
        out.append(split if a <= split < b else a)
    return out


def exhaustive(x, y, key, q):
    """Evaluate every split by row memberships. No binning or cumulative sums."""
    a, b = key
    splits = list(product(cuts(x[:, a]), cuts(x[:, b])))
    if not splits:
        return None, 0
    u, v = np.asarray(splits).T

    def cell(rows, i, j):
        return 2 * (rows[:, a, None] > i).astype(int) + (rows[:, b, None] > j).astype(
            int
        )

    ids = cell(x, u, v)
    counts = np.array([(ids == c).sum(axis=0) for c in range(4)])
    valid = np.all(counts >= 3, axis=0)
    if not valid.any():
        return None, 0
    counts = counts[:, valid]
    raw = np.array([1.0, -1.0, -1.0, 1.0])[:, None] / counts
    table = raw / np.abs(raw).mean(axis=0)
    i = np.arange(valid.sum())
    design = table[ids[:, valid], i]
    s = y @ design
    v4 = np.einsum("ij,ij->j", design, design) / 4
    strength = np.exp(s * s / (2 * (1 + v4))) / np.sqrt(1 + v4)
    coeff = strength * (s / (1 + v4)) / sum(strength)
    return table[cell(q, u[valid], v[valid]), i] @ coeff, len(i)


def verify_matrix(x, y, key):
    a, b = key
    ca, cb = cuts(x[:, a]), cuts(x[:, b])

    def probes(z):
        return [
            -np.inf,
            *[
                w
                for s in z
                for w in (np.nextafter(s, -np.inf), s, np.nextafter(s, np.inf))
            ],
            np.inf,
        ]

    ab = list(product(probes(ca), probes(cb)))
    q = np.zeros((len(ab), x.shape[1]))
    q[:, key] = ab
    q = np.vstack((q, x))
    pred, n = exhaustive(x, y, key, q)
    z = target.term(x, y, key)
    rev = target.term(x, y, key[::-1])
    inverted = target.term(x[::-1], 1 - y[::-1], key)
    if pred is None:
        assert z is rev is inverted is None
        return 0
    np.testing.assert_array_equal(z.cuts[0], ca)
    np.testing.assert_array_equal(z.cuts[1], cb)
    assert z.grid.shape == (len(ca) + 1, len(cb) + 1)
    check(z.margin(q), pred)
    check(rev.grid, z.grid.T)
    check(rev.margin(q), pred)
    check(inverted.margin(q), -pred)
    check(z.margin(x).sum(), 0)
    return n


def test_grids():
    rng = np.random.default_rng(676730)
    binary = np.asarray(list(product((0.0, 1.0), repeat=2)))
    for sizes in product((0, 2, 3, 7), repeat=4):
        x = np.repeat(binary, sizes, axis=0)
        y = (x[:, 0] != x[:, 1]).astype(int)
        assert verify_matrix(x, y, (0, 1)) == int(min(sizes) >= 3)
    # A full 8-by-8 staircase with all 49 admissible threshold pairs.
    z = np.repeat(np.asarray(list(product(range(8), repeat=2))), 3, axis=0)
    assert verify_matrix(z, (z[:, 0] + z[:, 1] >= 7).astype(int), (0, 1)) == 49
    for i in range(60):
        x = rng.normal(size=(64 + 64 * (i % 2), 5))
        x[:, 3] = rng.integers(0, 2 + i % 13, len(x))
        if i % 3 == 0:
            x[:, 0] = np.floor(x[:, 0] * 4)
        y = rng.integers(0, 2, len(x))
        verify_matrix(x, y, (3, 0))
    close = np.nextafter(1.0, np.inf)
    x = np.repeat(binary, 4, axis=0)
    x[:, 0] = np.where(x[:, 0] == 1.0, close, 1.0)
    assert verify_matrix(x, rng.integers(0, 2, len(x)), (0, 1)) == 1


def local_terms(paths, x, q):
    """Rebuild 066 proposals using original columns and raw path thresholds."""
    energy, each = {}, {}
    rows = np.vstack((x, q))
    for path in paths:
        t = np.flatnonzero(path.splits[:, 1] >= 0)
        a, b, u, v = path.splits[t].T
        left, right = path.active[a], path.active[b]
        ca = np.array([path.cuts[j][s] for j, s in zip(a, u, strict=True)])
        cb = np.array([path.cuts[j][s] for j, s in zip(b, v, strict=True)])

        cells = (rows[:, left] > ca).astype(int) + 2 * (rows[:, right] > cb)
        values = path.values[t, 1, cells]
        train, hold = values[: len(x)], values[len(x) :]
        power = path.trace[t, 6] ** 2
        check(np.mean(train * train, axis=0), power)
        for k, (i, j) in enumerate(zip(left, right, strict=True)):
            key = tuple(sorted((int(i), int(j))))
            each[key] = each.get(key, 0.0) + hold[:, k]
            if power[k] > 0:
                energy[key] = energy.get(key, 0.0) + power[k]
    leaders = sorted(energy, key=lambda k: (-energy[k], k))[:8]
    return {k: each[k] / len(paths) for k in leaders}


def oof(x, y, folds, cv, paths):
    scores = {}
    valid = 0
    for (a, v), bag in zip(folds, paths, strict=True):
        assert len(np.intersect1d(a, v)) == 0
        pos = np.sum(y[a])
        ref = (
            np.log((0.5 + pos) / (0.5 + len(a) - pos)) + 0.7 * cv[v, 4] + 0.3 * cv[v, 5]
        )
        residual = y[v] - 1 / (1 + np.exp(-ref))
        for key, local in local_terms(bag, x[a], x[v]).items():
            d, n = exhaustive(x[a], y[a], key, x[v])
            valid += n
            if d is None:
                d = np.zeros(len(v))
            scores.setdefault(key, np.zeros(4))[:] += np.array(
                [
                    sum(local * residual - local**2 / 8),
                    sum(d * residual),
                    sum(d**2) / 4,
                    1,
                ]
            )
    return scores, valid


def compare_scores(expected, seen):
    assert set(expected) == set(seen)
    for k in expected:
        check(expected[k], seen[k])


def choose(scores, kind):
    if not scores:
        return None, -np.inf, 0.0
    ranked = [
        (-(u - w / 2 if kind == "term" else gain), key, min(1.0, max(0.0, u / (w + 4))))
        for key, (gain, u, w, _) in scores.items()
    ]
    minus, key, weight = min(ranked)
    return key, -minus, weight


def policy(x, y, q, scores, kind, cut, rule):
    key, score, shrink = choose(scores, kind)
    if key is None or (cut != 0 and score <= np.log(cut)):
        return (-1, -1), 0.0, None
    w = 1.0 if rule == "full" else shrink
    if w == 0:
        return key, 0.0, None
    out, _ = exhaustive(x, y, key, q)
    if out is None:
        return key, 0.0, None
    return key, w, out * w


def test_policy():
    x = np.repeat(np.asarray(list(product([0.0, 1.0], repeat=3))), 6, axis=0)
    y = (x[:, 0] != x[:, 1]).astype(int)
    for cut in (2, 8, 24):
        exact = np.log(cut)
        for s in (np.nextafter(exact, -np.inf), exact, np.nextafter(exact, np.inf)):
            score = {(0, 1): (s, s, 0.0, 1)}
            for kind in ("term", "local"):
                model, w = target.refit(x, y, score, kind, cut, "soft")
                assert (model is not None) == (s > exact)
                check(w, s / 4 if s > exact else 0.0)
    assert target.refit(x, y, {}) == (None, 0.0)
    assert target.refit(x, y, {(0, 1): (8, -2, 1, 1)}, "local", 2, "soft") == (
        None,
        0.0,
    )
    assert target.refit(x, y, {(0, 1): (8, -2, 1, 1)}, "term", 0, "full")[1] == 1.0
    tied = {(1, 2): (9, 10, 1, 1), (0, 1): (9, 11, 3, 2)}
    for kind in ("term", "local"):
        assert target.select(tied, kind) == (
            (0, 1),
            9.5 if kind == "term" else 9.0,
            1.0,
        )
        assert target.refit(x * 0, y, tied, kind) == (None, 0.0)
    different = {(1, 2): (8, 2, 1, 2), (0, 1): (0, 4, 1, 1)}
    assert target.select(different, "local") == ((1, 2), 8.0, 0.4)
    assert target.select(different, "term") == ((0, 1), 3.5, 0.8)


def test_oof():
    rng = np.random.default_rng(676732)
    for p in (1, 2, 7, 23):
        x = rng.normal(size=(96, p))
        if p > 2:
            x[:, 2] = 0
        y = (
            (x[:, 0] * x[:, -1] > 0).astype(int)
            if p > 1
            else rng.integers(2, size=len(x))
        )
        cv = rng.normal(size=(len(x), 12))
        folds = [
            (np.setdiff1d(np.arange(len(x)), v), v)
            for v in np.array_split(rng.permutation(len(x)), 3)
        ]
        paths = [
            paths_local(x[a], y[a], 637 + 8192 * i) for i, (a, _) in enumerate(folds)
        ]
        expected, _ = oof(x, y, folds, cv, paths)
        compare_scores(expected, target.proposals(x, y, folds, 637, cv))
        inv = [[replace(path, values=-path.values) for path in bag] for bag in paths]
        compare_scores(expected, target.proposals(x, 1 - y, folds, 637, -cv, inv))
        for kind, cut, rule in MODES:
            key, w, d = policy(x, y, x, expected, kind, cut, rule)
            model, alpha = target.refit(x, y, expected, kind, cut, rule)
            check(w, alpha)
            assert (d is None) == (model is None)
            if model is not None:
                assert model.pair == key
                check(alpha * model.margin(x), d)


def replay(job):
    from data66 import unpack
    from gain66 import path
    from scale66 import read

    from boostpaths.signalpair import calibration

    x, y, q, truth, folds, seed = unpack(job)
    _, _, cv, full, _, fb = read(job)
    if fb:
        assert not folds
        scores, n = {}, 0
        actual = {}
        base = signal = np.full(
            len(q), np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))
        )
    else:
        paths = [
            paths_local(x[a], y[a], seed + 8192 * i) for i, (a, _) in enumerate(folds)
        ]
        scores, n = oof(x, y, folds, cv, paths)
        actual = target.proposals(x, y, folds, seed, cv, paths)
        compare_scores(scores, actual)
        w, step, _, rho, _ = calibration(y, cv[:, [2, 4, 5, 10, 11]])
        anchor = (1 - rho) * full[:, 2] + rho * full[:, 4]
        z = (w[0] - step[0]) * anchor + w[1] * full[:, 5] + w[2]
        base = z + full[:, 6:8] @ step
        with np.load(path(job), allow_pickle=False) as g:
            signal = z + g["pred"][:, :2] @ step

    def risk(f):
        return np.mean(
            np.logaddexp(0.0, -f) * truth + np.logaddexp(0.0, f) * (1 - truth)
        )

    rows = []
    for kind, cut, rule in MODES:
        key, weight, d = policy(x, y, q, scores, kind, cut, rule)
        model, alpha = target.refit(x, y, actual, kind, cut, rule)
        check(alpha, weight)
        assert (model is None) == (d is None)
        if model is not None:
            assert model.pair == key
            check(model.margin(q) * alpha, d)
        if d is None:
            d = 0.0
        changed = int(np.max(np.abs(d)) > 1.0e-10)
        rows.append(
            [
                *job[:4],
                f"{kind}_{cut}_{rule}",
                len(scores),
                *key,
                int(key != (-1, -1)),
                int(weight > 0),
                weight,
                changed,
                changed * int(key == (0, 1)),
                risk(base + d),
                risk(signal + d),
            ]
        )
    return rows, len(scores), n


def all_cases(workers):
    import pandas as pd
    from data66 import cases
    from scout66 import init

    keys = ["panel", "task", "repeat", "B", "model"]
    fields = [
        "nominated",
        "x1",
        "x2",
        "approved",
        "used",
        "weight",
        "changed",
        "target",
        "risk",
        "extra",
    ]
    rows = []
    total = 0
    valid = 0
    jobs = [*cases("pilot"), *cases("synthetic")]
    with ProcessPoolExecutor(workers, initializer=init) as pool:
        for i, (chunk, amount, n) in enumerate(pool.map(replay, jobs, chunksize=3), 1):
            rows.extend(chunk)
            total += amount
            valid += n
            if i % 250 == 0:
                print(i, "cases checked", flush=True)
    data = pd.DataFrame(rows, columns=keys + fields).set_index(keys).sort_index()
    old = pd.read_csv(HERE / "target_rows.csv.gz").set_index(keys).sort_index()[fields]
    assert (
        data.index.is_unique and data.index.equals(old.index) and len(data) == 1016 * 16
    )
    for name in fields:
        if name in ("risk", "extra", "weight"):
            check(data[name], old[name])
            print(name, "max error", np.max(abs(data[name] - old[name])))
        else:
            np.testing.assert_array_equal(data[name], old[name])
    print(
        "verified",
        len(rows),
        "rows,",
        total,
        "OOF pairs,",
        valid,
        "valid training splits",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replay", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    a = p.parse_args()
    test_grids()
    test_policy()
    test_oof()
    print(
        "318 grid cases, threshold boundaries, ties and all 16 policies verified",
        flush=True,
    )
    if a.replay:
        all_cases(a.workers)
