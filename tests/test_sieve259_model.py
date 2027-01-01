from itertools import combinations
from math import comb

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone

from boostpaths.sieve_paths import SieveBoost, SieveBoostEnsemble
from boostpaths.sieve_paths.encoding import SieveEncoder
from boostpaths.sieve_paths.gate import solve, _counts
from boostpaths.loom_paths import LoomBoost


def signal(n=3200):
    rng = np.random.default_rng(42)
    x = np.column_stack((rng.integers(6, size=(n, 2)), rng.integers(90, size=n), rng.normal(size=n)))
    y = (x[:, :2].sum(1) % 2).astype(int)
    return x, y


def test_nested_no_own_label_including_pair_screening():
    x, y = signal(1800)
    g = np.arange(len(x))//3
    a = SieveEncoder()
    u, init = a.fit_transform(x, y, np.arange(4), [0, 1, 2], g)
    assert a.checks_[-1]["active"] >= 1
    assert (0, 1) in a.adjustments_
    assert (np.ptp(a.fold_ids_.reshape(-1, 3), axis=1) == 0).all()
    for k in range(5):
        b = SieveEncoder()
        held = a.fold_ids_ == k
        other = np.where(held, 1-y, y)
        v, changed = b.fit_transform(x, other, np.arange(4), [0, 1, 2], g)
        np.testing.assert_array_equal(u[held], v[held])
        np.testing.assert_array_equal(init[held], changed[held])
        assert a.checks_[k] == b.checks_[k]


def test_counts_ignore_repeated_rows():
    a = np.array([3, 3, 1, 3, 1, 2])
    g = np.array([0, 0, 0, 1, 2, 1])
    np.testing.assert_array_equal(_counts(a, g, 5), [0, 2, 1, 2, 0])


def test_duplicate_entities_rejected():
    x, y = signal(100)
    x[1] = x[0]
    with pytest.raises(ValueError, match="duplicate"):
        SieveBoost(n_estimators=1).fit(x, y, entities=np.arange(len(y)))


def test_empty_gate_and_duality_bound():
    base = np.zeros(100)
    d = np.linspace(-1, 1, len(base))[:, None]
    y = np.arange(100) > 40
    beta, lower, gap = solve(base, d, y, np.array([100.]))
    assert beta[0] == lower == gap == 0.
    beta, lower, gap = solve(base, d, y, np.array([21.]))
    grid = np.linspace(0, 1, 2001)
    z = d @ grid[None, :]
    best = (np.log(2.)-np.logaddexp(0., z)+z*y[:, None]).sum(0)-21*grid
    assert 0 < beta[0] < 1 and lower > 0 and gap < 1.e-6
    assert lower+gap >= best.max()-1.e-10
    assert abs(float(d[:, 0] @ (y-expit(d[:, 0]*beta[0])))-21.) < 1.e-6


def exact(model, x, r):
    p = x.shape[1]
    result = np.zeros_like(x)
    for k in range(p):
        for s in combinations(range(p), k):
            z = np.broadcast_to(r, x.shape).copy()
            z[:, s] = x[:, s]
            before = model.decision_function(z)
            for j in set(range(p)).difference(s):
                u = z.copy()
                u[:, j] = x[:, j]
                result[:, j] += (model.decision_function(u)-before)/(p*comb(p-1, k))
    return result


@pytest.mark.parametrize("policy", ["main", "loose", "sieve"])
def test_prediction_and_all_coalitions(policy):
    x, y = signal()
    m = clone(SieveBoost(n_estimators=5, policy=policy))
    m.fit(x[:2700], y[:2700], eval_set=(x[2700:], y[2700:]), cats=[0, 1, 2])
    q, r = x[-10:].copy(), x[71].copy()
    q[2, 0], r[1], q[3, 2] = 900., -13., 999.
    if policy == "main":
        assert not m.encoder_.adjustments_
    else:
        assert (0, 1) in m.encoder_.adjustments_
    a, phi = m.explain(q, reference=r)
    np.testing.assert_allclose(phi, exact(m, q, r), atol=1.e-12)
    np.testing.assert_allclose(a+phi.sum(1), m.decision_function(q), atol=1.e-12)
    np.testing.assert_allclose(a, m.decision_function(r[None])[0], atol=1.e-12)
    loss = np.logaddexp(0., (1.-2*y[2700:])*m.decision_function(x[2700:])).mean()
    assert abs(loss-min(m.validation_curve_)) < 1.e-12


def test_no_categories_reduces_to_previous_learner():
    x, y = signal(320)
    params = dict(n_estimators=8, random_state=8)
    a, b = [m(**params).fit(x, y) for m in (LoomBoost, SieveBoost)]
    np.testing.assert_array_equal(a.rules_, b.rules_)
    np.testing.assert_array_equal(a.values_, b.values_)
    np.testing.assert_allclose(a.decision_function(x), b.decision_function(x), atol=1.e-14)


def test_ensemble_strings_and_references():
    x, y = signal(500)
    model = clone(SieveBoostEnsemble(n_estimators=3)).fit(
        x[:400], y[:400].astype(str), eval_set=(x[400:], y[400:].astype(str)), cats=[0, 1])
    base, phi = model.explain(x[:10], reference=x[-3:])
    assert set(model.classes_) == {"0", "1"}
    np.testing.assert_allclose(base+phi.sum(1), model.decision_function(x[:10]), atol=1.e-12)


@pytest.mark.parametrize("kwargs", [dict(alpha=0.), dict(policy="oracle"), dict(max_pairs=-1)])
def test_bad_policy(kwargs):
    x, y = signal(100)
    with pytest.raises(ValueError):
        SieveBoost(**kwargs).fit(x, y, cats=[0, 1])
