"""Numerical integration, exhaustive split search and shared-state checks for 032."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import beta, expit

pytest.importorskip("numba")

from boostpaths import priority, random_priority
from boostpaths.expected_priority import _positive, _table, fit


def _integral(x, n):
    """Direct angular integral. Does not use either tabulation or incomplete beta."""
    m = n - 1
    r = np.sqrt(m)
    if m == 1:
        return (max(0., x-1) + max(0., x+1)) / 2
    end = np.arccos(np.clip(-x/r, -1., 1.))
    value = quad(lambda t: (x+r*np.cos(t)) * np.sin(t)**(m-2),
                 0., end, epsabs=1e-14, epsrel=1e-12, points=[np.pi/2])[0]
    return value / beta(.5, (m-1)/2)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 11, 64, 166, 550, 2400])
def test_spherical_integral(n):
    table, inverse = _table(n)
    for x in (-10.1, -3.4, -1.237, -.09, -.000123, 0., .000123, .33, .77, 1.65,
              2.71, 4.13, 8.31, 10.1):
        trial = _positive(x, 1., n, table, inverse)
        assert abs(trial - _integral(x, n)) < 3.01e-9
        assert trial >= max(0., x)
        assert _positive(x, 0., n, table, inverse) == max(0., x)


def test_exhaustive_search_on_raw_rows():
    """Independently enumerate every threshold in every open node, every step."""
    rng = np.random.default_rng(12847)
    n = 107
    X = rng.normal(size=(n, 3))
    y = (rng.normal(size=n) + X[:, 0] * X[:, 1] + .7 * X[:, 2] > 0).astype(float)
    eta, l2, lam, amp = .15, 2., .7, .5
    model = fit(X, y, rounds=5, eta=eta, l2=l2, lam=lam, k=amp, leaves=6, min_rows=7,
                n_bins=7, min_gain=.03)
    bins = np.quantile(X, np.arange(1, 7)/7, axis=0, method="lower")
    margin = np.zeros(n)
    actual, steps = model.trace(X)
    for t in range(5):
        p = expit(margin)

        def direct(rows):
            g = (p[rows] - y[rows]).sum()
            h = (p[rows] * (1.-p[rows])).sum()
            v = -eta * g / (h+l2)
            return v, -.5 * g * v

        queue = {0: np.arange(n)}
        while len(queue) < 6:
            best, choice = .03 + 1e-12, None
            for node, rows in queue.items():
                vp, ap = direct(rows)
                for j, cuts in enumerate(bins.T):
                    for b, threshold in enumerate(cuts):
                        mask = X[rows, j] <= threshold
                        left, right = rows[mask], rows[~mask]
                        if min(len(left), len(right)) < 7:
                            continue
                        vl, al = direct(left)
                        vr, ar = direct(right)
                        gain = al + ar - ap
                        if t and gain > best:
                            old, new = np.zeros(n), np.zeros(n)
                            old[rows], new[left], new[right] = vp, vl, vr
                            w = new - old
                            d = np.sum(new**2 - old**2)
                            sd = 2*eta*amp * np.sqrt(n) * np.std(w, ddof=1)
                            charge = sd * _integral(d/sd, n) if sd else max(d, 0.)
                            gain -= lam/2 * charge
                        if gain > best:
                            best, choice = gain, (node, j, b, left, right)
            if choice is None:
                break
            node, j, b, left, right = choice
            first = 2 * len(queue) - 1
            assert (model.features[t, node], model.borders[t, node],
                    model.children[t, node]) == (j, b, first)
            del queue[node]
            queue[first], queue[first+1] = left, right
        for node, rows in queue.items():
            assert (actual[rows, t] == node).all()
            value = direct(rows)[0]
            np.testing.assert_allclose(steps[rows, t], value, atol=1e-14, rtol=0.)
            margin[rows] += value


@pytest.mark.parametrize("growth", ["leaf", "depth"])
def test_audits_and_limits(growth):
    rng = np.random.default_rng(554)
    X = rng.normal(size=(320, 5))
    y = rng.integers(2, size=len(X))
    options = dict(eta=.12, rounds=16, seed=7, growth=growth, leaves=12)
    baseline = priority.fit(X, y, **options)
    zero = priority.fit(X, y, mode="zero", lam=.5, **options)
    np.testing.assert_array_equal(baseline.margin(X), fit(X, y, lam=0., **options).margin(X))
    np.testing.assert_array_equal(zero.margin(X), fit(X, y, k=0., **options).margin(X))
    audit = fit(X, y, audit=True, **options)
    sampled = random_priority.fit(X, y, mode="gaussian", k=.5, lam=.5, audit=True, **options)
    np.testing.assert_array_equal(baseline.margin(X), audit.margin(X))
    np.testing.assert_array_equal(audit.events[:, 1], sampled.events[:, 0])
    assert not audit.events[0].any()
    assert (audit.events[1:].sum(axis=2)
            == (baseline.features[1:] >= 0).sum(axis=1)[:, None]).all()
    assert fit(X, y, audit=True, k=0., **options).events[:, 2, 1:].sum() == 0
    usual = fit(X, y, **options)
    doubled = fit(X, y, resolution=8192, **options)
    np.testing.assert_array_equal(usual.margin(X), doubled.margin(X))
    np.testing.assert_array_equal(usual.features[0], baseline.features[0])


def test_invalid_settings():
    with pytest.raises(ValueError):
        fit([[0], [1]], [1, 0], k=-1.)
    with pytest.raises(ValueError):
        fit([[0], [1]], [1, 0], lam=np.inf)
    with pytest.raises(ValueError):
        fit([[0], [1]], [1, 0], resolution=0)
