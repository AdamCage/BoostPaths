"""Independent checks for 064. Synthetic matrices and explicit row vectors."""

import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from signal064 import marginal_scores, neighborhood, paths, paths_global

from boostpaths.pair_kernel import guard_score, train
from boostpaths.pairboost import encode, schedule


def oracle(x, y, a, b, u, v, radius):
    w = np.zeros(len(y))
    for k, l in product(
        range(u - radius, u + radius + 1), range(v - radius, v + radius + 1)
    ):
        ids = (x[a] > k) + 2 * (x[b] > l)
        groups = [ids == c for c in range(4)]
        if all(g.any() for g in groups):
            row = sum(
                s * g / g.sum() for s, g in zip((1, -1, -1, 1), groups, strict=True)
            )
            w += row / (row @ row)
    return 4 * (y @ w) ** 2 / (w @ w) if w @ w else 0.0


def margin(x, y):
    out = []
    for col in x:
        scores = [0.0]
        for k in range(int(col.max())):
            left = col <= k
            w = left / left.sum() - (~left) / (~left).sum()
            scores.append(4 * (y @ w) ** 2 / (w @ w))
        out.append(max(scores))
    return np.array(out)


def vectors():
    checked = 0
    worst = 0.0
    for n in (19, 64, 128):
        r = np.random.default_rng([640701, 99, n])
        y = r.integers(2, size=n).astype(float)
        x = r.integers(0, 8, (5, n)).astype(np.uint8)
        x[0] //= 4
        x[1] = x[2]
        x[3] //= 2
        # The path encoder always removes empty bins.
        x = np.array([np.unique(col, return_inverse=True)[1] for col in x], np.uint8)
        bins = x.max(axis=1).astype(int) + 1
        np.testing.assert_allclose(
            marginal_scores(x, bins, y), margin(x, y), atol=1e-12
        )
        for a, b in combinations(range(len(x)), 2):
            for u, v, radius in product(range(bins[a] - 1), range(bins[b] - 1), (0, 1)):
                expected = oracle(x, y, a, b, u, v, radius)
                actual = neighborhood(x, bins, y, a, b, u, v, radius)
                worst = max(worst, abs(expected - actual))
                if radius == 0:
                    ids = (x[a] > u) + 2 * (x[b] > v)
                    worst = max(worst, abs(actual - guard_score(ids, y)))
                checked += 1
    assert worst < 2e-12
    print("Explicit contrast checks", checked, "max error", worst)


def trajectory(model):
    total, granted = 0, 0
    for j in range(6):
        rng = np.random.default_rng([640701, 101, j])
        raw = rng.normal(size=(96, 7))
        y = ((raw[:, 0] > 0) ^ (raw[:, 1] > 0) ^ (rng.random(96) < 0.13)).astype(float)
        if j == 0:
            raw[:] = 1.0
        if j == 1:
            raw[:, 1:] = 0
        if j == 2:
            raw = np.sign(raw)
        if j == 3:
            raw[:, 3:6] = 4
        for m, f in enumerate(model(raw, y, 541, members=2)):
            x = encode(raw, f.active, f.cuts)
            bins = np.array([len(row) + 1 for row in f.cuts])
            main = margin(x, y)
            penalty = 2 * np.log(2 * len(x))
            if model is paths_global:
                penalty = max(penalty, main.max())
            keep = np.zeros(len(f.splits) + 1, bool)
            prev = None
            for t, (a, b, u, v) in enumerate(f.splits):
                if b >= 0:
                    peak = oracle(x, y, a, b, u, v, 1)
                    keep[t + 1] = (keep[t] and prev == (a, b)) or (
                        peak > penalty + max(main[a], main[b])
                    )
                prev = (a, b)
            np.testing.assert_array_equal(f.trace[:, 7], keep[1:])
            np.testing.assert_array_equal(f.trace[:, 8], keep[:-1])
            edges, spare = schedule(len(x), len(f.splits), [541, 63071, m])
            ref = train(
                x, bins, y, edges, spare, True, False, f.init, 0.04, True, keep[:-1]
            )
            np.testing.assert_array_equal(f.splits, ref[0])
            np.testing.assert_array_equal(f.values, ref[1])
            np.testing.assert_array_equal(f.trace[:, :7], ref[2][:, :7])
            np.testing.assert_array_equal(f.trace[:, 8:], ref[2][:, 8:])
            total += len(f.splits)
            granted += keep[:-1].sum()
    assert 0 < granted < total
    print(model.__name__, "rounds and permissions checked", total, granted)


def competing_marginal():
    # Independent balanced axes. P(Y=1|x)=.5+.25*c+.2*xor(a,b), with signs ±1.
    # This fixture deliberately includes an interaction worth protecting and
    # a stronger effect on an unrelated axis. It exposes the cost of Global.
    x = np.repeat(list(product((0, 1), repeat=4)), 20, axis=0).astype(float)
    parity = np.where(x[:, 0] == x[:, 1], 1, -1)
    main = 2 * x[:, 2] - 1
    y = (np.arange(len(x)) % 20 < 10 + 5 * main + 4 * parity).astype(float)
    np.testing.assert_allclose(margin(x.T, y), [0, 0, 80, 0], atol=1e-12)
    np.testing.assert_allclose(oracle(x.T, y, 0, 1, 0, 0, 1), 51.2, atol=1e-12)
    local = paths(x, y, 541, members=1)[0]
    protected = paths_global(x, y, 541, members=1)[0]
    assert local.trace[:, 8].any()
    assert not protected.trace[:, 8].any()
    assert (protected.columns() == [0, 1]).all(axis=1).any()


if __name__ == "__main__":
    vectors()
    trajectory(paths)
    trajectory(paths_global)
    competing_marginal()
