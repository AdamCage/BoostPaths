"""Independent direct enumeration, formula and queue invariants for 026–027."""
import numpy as np
import pytest
from scipy.special import expit

pytest.importorskip("numba")

from boostpaths.priority import MODES, _scan, fit


def _enumerate(X, y, mode, growth, lam, *, rounds, leaves, min_rows, n_bins,
               min_gain, eta, l2, seed):
    """Deliberately rebuild every partition and residual sum from raw rows."""
    borders = np.quantile(X, np.arange(1, n_bins) / n_bins, axis=0, method="lower")
    rng = np.random.default_rng(seed)
    margin = np.zeros(len(y))
    increments, ids, decisions = [], [], []
    previous = np.zeros_like(margin)
    for t in range(rounds):
        p = expit(margin)
        d = previous if mode == "history" else np.zeros(len(y))
        if t and mode == "shuffle":
            d = rng.permutation(previous)

        def direct(rows):
            g = (p[rows] - y[rows]).sum()
            h = (p[rows] * (1. - p[rows])).sum()
            v = -eta * g / (h + l2)
            return v, -.5 * g * v, ((v - d[rows])**2).sum()

        queue = {0: (0, np.arange(len(y)))}
        splits = []
        while len(queue) < leaves:
            best, choice = None, None
            for node, (depth, rows) in queue.items():
                _, ap, rp = direct(rows)
                for j, cuts in enumerate(borders.T):
                    for b, threshold in enumerate(np.unique(cuts)):
                        goes_left = X[rows, j] <= threshold
                        left, right = rows[goes_left], rows[~goes_left]
                        if min(len(left), len(right)) < min_rows:
                            continue
                        _, al, rl = direct(left)
                        _, ar, rr = direct(right)
                        gain = al + ar - ap
                        if mode != "standard" and t:
                            gain -= lam / 2 * max(0., rl + rr - rp)
                        key = (-depth if growth == "depth" else 0, gain)
                        if gain > min_gain + 1e-12 and (best is None or key > best):
                            best, choice = key, (node, j, b, depth, left, right)
            if choice is None:
                break
            node, j, b, depth, left, right = choice
            first = 2 * len(queue) - 1
            del queue[node]
            queue[first], queue[first+1] = (depth+1, left), (depth+1, right)
            splits.append((node, j, b))
        previous = np.zeros_like(margin)
        membership = np.zeros(len(y), int)
        for node, (_, rows) in queue.items():
            previous[rows] = direct(rows)[0]
            membership[rows] = node
        margin += previous
        increments.append(previous)
        ids.append(membership)
        decisions.append(splits)
    return np.column_stack(ids), np.column_stack(increments), decisions


@pytest.mark.parametrize("growth", ["leaf", "depth"])
@pytest.mark.parametrize("mode", MODES)
def test_priority_matches_full_enumeration(mode, growth):
    rng = np.random.default_rng(12847)
    X = rng.normal(size=(107, 3))
    X[:, 2] = np.round(X[:, 2])
    y = (rng.normal(size=len(X)) + X[:, 0] * X[:, 1] + .7 * X[:, 2] > 0).astype(float)
    settings = dict(mode=mode, growth=growth, lam=.7, eta=.15, l2=2., rounds=7,
                    leaves=6, min_rows=7, min_gain=.03, n_bins=7, seed=13)
    expected_ids, expected_steps, splits = _enumerate(X, y, **settings)
    model = fit(X, y, **settings)
    ids, steps = model.trace(X)
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_allclose(steps, expected_steps, atol=1e-14)
    for t, choices in enumerate(splits):
        for node, j, b in choices:
            assert (model.features[t, node], model.borders[t, node]) == (j, b)


def test_numerical_example_from_agenda():
    a, b = np.repeat([1, 1, -1, -1], 10), np.repeat([1, -1, 1, -1], 10)
    y = np.concatenate([np.arange(10) < k for k in (7, 6, 5, 2)])
    bins = (np.column_stack([a, b]) < 0).astype(np.int32)
    d = -.08 * a + .025 * b
    stats = np.column_stack([np.ones(40), .5-y, np.full(40, .25), d, d])
    vp, gains, features, _ = _scan(bins, np.arange(40), stats, 2, .1, 0., 1, .5, 1e-12)
    assert vp == 0.
    np.testing.assert_allclose(gains, [.18, .08, .144, .08], atol=1e-12)
    np.testing.assert_array_equal(features, [0, 1, 0, 1])


def test_nonpositive_gain_cannot_be_rescued():
    X = np.repeat([0., 1.], 16)[:, None]
    y = np.tile([0, 1], 16)
    for mode in MODES:
        model = fit(X, y, mode=mode, lam=100., rounds=3)
        assert np.all(model.features == -1)
        assert not model.margin(X).any()


def test_mode_invariants_and_shadow_comparisons():
    rng = np.random.default_rng(304)
    X = rng.normal(size=(400, 5))
    y = rng.integers(2, size=len(X))
    reference = fit(X, y, rounds=6)
    for mode in MODES:
        zero = fit(X, y, rounds=6, mode=mode, lam=0.)
        charged = fit(X, y, rounds=6, mode=mode, lam=1.)
        np.testing.assert_array_equal(zero.margin(X), reference.margin(X))
        np.testing.assert_array_equal(charged.features[0], reference.features[0])
        np.testing.assert_array_equal(charged.values[0], reference.values[0])
    for lam in (0., .5, 1e10):
        audited = fit(X, y, rounds=6, audit_lam=lam)
        np.testing.assert_array_equal(reference.margin(X), audited.margin(X))
        splits = (reference.features >= 0).sum(axis=1)
        assert not audited.events[0].any()
        assert (audited.events[1:].sum(axis=2) == splits[1:, None]).all()
        if lam == 0.:
            assert not audited.events[:, :, 1:].any()
        else:
            assert audited.events[:, :, 1:].sum() > 0


def test_unconstrained_growth_and_root_only_predictions():
    rng = np.random.default_rng(554)
    X = rng.normal(size=(100, 4))
    y = rng.integers(2, size=len(X))
    # Each leaf contains at least ten rows, so no queue can hit this budget.
    for mode in MODES:
        settings = dict(rounds=9, min_rows=10, leaves=12, lam=.6, mode=mode)
        leaf = fit(X, y, growth="leaf", **settings)
        depth = fit(X, y, growth="depth", **settings)
        np.testing.assert_array_equal(leaf.margin(X), depth.margin(X))
    one = fit(X, y, leaves=1)
    constant = fit(np.ones_like(X), y)
    np.testing.assert_array_equal(one.margin(X), constant.margin(X))


@pytest.mark.parametrize("kw", [
    {"mode": "bad"}, {"growth": "bad"}, {"lam": -1}, {"eta": 0.}, {"l2": 0.},
    {"leaves": 0}, {"rounds": .5}, {"min_rows": 0}, {"min_gain": -.01},
    {"n_bins": 1}, {"mode": "zero", "audit_lam": .1}, {"audit_lam": np.nan},
])
def test_invalid_settings(kw):
    with pytest.raises(ValueError):
        fit([[1.], [2.]], [0, 1], **kw)


def test_invalid_data():
    with pytest.raises(ValueError):
        fit([[1.], [np.nan]], [0, 1])
    with pytest.raises(ValueError):
        fit([[1.], [2.]], [0, 2])
    with pytest.raises(ValueError):
        fit([[1.], [2.]], [0, 1]).margin([[1., 2.]])
