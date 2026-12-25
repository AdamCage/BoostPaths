"""034 estimator tests, independent of any outcome in the 034 panel."""
import numpy as np
import pytest
from scipy.special import expit

pytest.importorskip("numba")

from boostpaths import cohorts, permutation_average as pa, priority, worlds


def _assert_same(a, b, X):
    for arr in ("features", "borders", "children", "values", "depths", "events"):
        assert getattr(a, arr).tobytes() == getattr(b, arr).tobytes()
    for u, v in zip(a.thresholds, b.thresholds, strict=True):
        assert u.tobytes() == v.tobytes()
    assert a.margin(X).tobytes() == b.margin(X).tobytes()


@pytest.mark.parametrize("source", worlds.WORLDS + cohorts.DATASETS)
def test_one_draw_bytewise_equals_original(source):
    if source in worlds.WORLDS:
        sample = worlds.generate(source, 701, 8672)
        X, y = sample.X, sample.y
    else:
        X, y = cohorts.load(source)
    for params in (dict(lam=.5, seed=76501),
                   dict(lam=1., seed=7630, min_rows=7, n_bins=12, growth="depth",
                        min_gain=.02, leaves=11, eta=.12, l2=1., rounds=13)):
        base = priority.fit(X[:517], y[:517], mode="shuffle", **params)
        replica = pa.fit(X[:517], y[:517], draws=1, **params)
        _assert_same(base, replica, X)


@pytest.mark.parametrize("draws", [1, 2, 16, 64])
def test_permutations_reproduce_both_streams(draws):
    seed = 155
    first, reference = (np.random.default_rng(seed) for _ in range(2))
    extra, expected = (np.random.default_rng(np.random.SeedSequence([seed, 34000]))
                       for _ in range(2))
    buffer = np.empty((draws, 137))
    for t in range(8):
        values = np.arange(137, dtype=float) / (t+1)
        trial = pa._permutations(values, first, extra, buffer)
        assert trial.flags.c_contiguous
        np.testing.assert_array_equal(trial[:, 0], reference.permutation(values))
        for r in range(1, draws):
            np.testing.assert_array_equal(trial[:, r], expected.permutation(values))


def test_positive_part_precedes_average():
    # One candidate, two opposite orderings of the same four previous steps.
    # An average of raw changes would cancel part of the positive charge.
    bins = np.array([[0], [0], [1], [1]], np.int32)
    g = np.array([-.5, -.5, .5, .5])
    h = np.full(4, .25)
    perm = np.array([[.25, -.25], [.25, -.25], [-.25, .25], [-.25, .25]])
    vp, score, j, b = pa._scan(bins, np.arange(4), g, h, perm, 2, .1, .5,
                               1, .5, 1e-12, False)
    assert vp == 0.
    assert (j, b) == (0, 0)
    q = np.array([.1, .1, -.1, -.1])[:, None]
    changes = ((q-perm)**2 - perm**2).sum(axis=0)
    assert min(changes) < 0 < max(changes)
    assert score == pytest.approx(.1 - .25 * np.maximum(0., changes).mean())
    assert score != pytest.approx(.1 - .25 * max(0., changes.mean()))


@pytest.mark.parametrize("growth", ["leaf", "depth"])
def test_full_enumeration_with_shared_permutations(growth):
    """Rebuild the queue from raw rows and full squared residuals per draw."""
    rng = np.random.default_rng(12847)
    n = 107
    X = rng.normal(size=(n, 3))
    y = (rng.normal(size=n) + X[:, 0] * X[:, 1] + .7 * X[:, 2] > 0).astype(float)
    eta, l2, lam, draws, seed = .15, 2., .7, 16, 15
    model = pa.fit(X, y, rounds=6, eta=eta, l2=l2, lam=lam, draws=draws, seed=seed,
                   leaves=6, min_rows=7, n_bins=7, min_gain=.03, growth=growth)
    first = np.random.default_rng(seed)
    extra = np.random.default_rng(np.random.SeedSequence([seed, 34000]))
    bins = np.quantile(X, np.arange(1, 7)/7, axis=0, method="lower")
    margin = np.zeros(n)
    actual, steps = model.trace(X)
    for t in range(6):
        p = expit(margin)
        d = np.zeros((n, 1))
        if t:
            d = np.column_stack([first.permutation(previous)] +
                                [extra.permutation(previous) for _ in range(draws-1)])

        def direct(rows):
            g = (p[rows] - y[rows]).sum()
            h = (p[rows] * (1.-p[rows])).sum()
            v = -eta * g / (h+l2)
            return v, -.5 * g * v, ((v - d[rows])**2).sum(axis=0)

        queue = {0: (0, np.arange(n))}
        while len(queue) < 6:
            best, choice = None, None
            for node, (depth, rows) in queue.items():
                _, ap, rp = direct(rows)
                for j, cuts in enumerate(bins.T):
                    for b, threshold in enumerate(cuts):
                        mask = X[rows, j] <= threshold
                        left, right = rows[mask], rows[~mask]
                        if min(len(left), len(right)) < 7:
                            continue
                        _, al, rl = direct(left)
                        _, ar, rr = direct(right)
                        gain = al + ar - ap
                        if t:
                            gain -= lam/2 * np.maximum(0., rl+rr-rp).mean()
                        key = (-depth if growth == "depth" else 0, gain)
                        if gain > .03 + 1e-12 and (best is None or key > best):
                            best, choice = key, (node, j, b, depth, left, right)
            if choice is None:
                break
            node, j, b, depth, left, right = choice
            first_child = 2*len(queue) - 1
            assert (model.features[t, node], model.borders[t, node],
                    model.children[t, node]) == (j, b, first_child)
            del queue[node]
            queue[first_child], queue[first_child+1] = (depth+1, left), (depth+1, right)
        previous = np.empty(n)
        for node, (_, rows) in queue.items():
            assert (actual[rows, t] == node).all()
            previous[rows] = direct(rows)[0]
        np.testing.assert_allclose(steps[:, t], previous, atol=1e-14, rtol=0.)
        margin += previous


def test_limits_reproducibility_and_prefix():
    rng = np.random.default_rng(178)
    X, y = rng.normal(size=(291, 5)), rng.integers(2, size=291)
    standard = priority.fit(X, y, rounds=9)
    for draws in (16, 64):
        _assert_same(standard, pa.fit(X, y, rounds=9, lam=0., draws=draws), X)
        model = pa.fit(X, y, draws=draws, rounds=9)
        repeated = pa.fit(X, y, draws=draws, rounds=9)
        _assert_same(model, repeated, X)
        np.testing.assert_array_equal(standard.values[0], model.values[0])
        prefix = pa.fit(X, y, draws=draws, rounds=6)
        np.testing.assert_array_equal(prefix.trace(X)[1], model.trace(X)[1][:, :6])
    root = pa.fit(X, y, leaves=1)
    _assert_same(root, priority.fit(X, y, mode="shuffle", leaves=1, lam=.5), X)


@pytest.mark.parametrize("kw", [{"draws": 0}, {"draws": -1}, {"draws": True}, {"draws": .5},
                                {"seed": -1}, {"growth": "bad"}, {"lam": np.inf}])
def test_invalid_settings(kw):
    with pytest.raises(ValueError):
        pa.fit([[1.], [2.]], [0, 1], **kw)
