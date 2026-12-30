"""Independent checks for the two-coordinate update and its training context."""
import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.contrast import ContrastBoost, _encode
from boostpaths.pulse import PulseBoost, PulsePath
from boostpaths.pulse_kernel import optimum, select


@pytest.mark.parametrize("charge", [0.0, 0.9, 3.0])
def test_box_dominates_grid_and_is_achieved(charge):
    rng = np.random.default_rng(576)
    v = np.linspace(0, 1, 81)
    grid = np.column_stack([np.tile(v, len(v)), np.repeat(v, len(v))])
    for i in range(90):
        d = rng.normal(size=(5, 2))
        if i % 4 == 0:
            d[:, 1] = (i % 3 - 1) * d[:, 0]
        if i == 1:
            d.fill(0)
        q = d.T @ d
        g = rng.normal(size=2) * 4
        score, a, b = optimum(g[0], g[1], q[0, 0], q[0, 1], q[1, 1], charge)
        assert 0 <= a <= 1 and 0 <= b <= 1
        norm = np.linalg.norm(d @ [a, b])
        assert score == pytest.approx(g @ [a, b] - 0.5*norm**2 - charge*norm, abs=1e-8)
        norms = np.linalg.norm(grid @ d.T, axis=1)
        assert score >= np.max(grid @ g - 0.5*norms**2 - charge*norms) - 1e-9


def test_bound_covers_selected_step_and_enlarges_line():
    rng = np.random.default_rng(7)
    for _ in range(60):
        f, anchor = rng.normal(size=(2, 100))
        base = f + anchor
        base[0] = 0
        y = rng.integers(2, size=100)
        h = rng.normal(size=(8, 100))
        q = np.divide(np.tanh(base / 2), 2*base, out=np.full(100, 0.25), where=base != 0)
        args = (y - expit(base), q, anchor, h, 0.9)
        j, a, b, certified = select(*args, 0)
        assert certified >= max(select(*args, rule)[3] for rule in (1, 2)) - 1e-10
        delta = -a * anchor + b * h[j]
        change = np.sum(y*delta + np.logaddexp(0, base) - np.logaddexp(0, base + delta))
        assert change >= certified + 0.9 * np.sqrt(q @ delta**2) - 1e-10


def test_line_matches_original_trajectory():
    x = np.random.default_rng(55).normal(size=(321, 10))
    y = (x[:, :3] > 0).sum(axis=1) % 2
    params = dict(n_estimators=50, depth=4, l2=6.0, penalty=0.5, random_state=21)
    first = ContrastBoost(**params).fit(x, y)
    second = PulsePath(**params, rule="line", max_gap=1, radius=0.07).fit(x, y)
    np.testing.assert_allclose(first.decision_function(x), second.decision_function(x), atol=1e-10)


def test_disjoint_selection_and_backoff_with_zero_winners():
    x = np.random.default_rng(99).normal(size=(300, 6))
    y = x[:, 0] > x[:, 1]
    m = PulsePath(n_estimators=35, penalty=1000, max_gap=8, random_state=2).fit(x, y)
    assert [i for i, s in enumerate(m.steps_) if s.searched] == [0, 2, 6, 14, 22, 30]
    assert all(s.bound == s.removed == s.share == 0 for s in m.steps_)
    original = ContrastBoost(n_estimators=35, depth=4, l2=6., policy="tree", random_state=2)
    np.testing.assert_array_equal(m.decision_function(x), original.fit(x, y).decision_function(x))
    # In a first probe, permuting only the scoring labels cannot affect the tree.
    rng = np.random.default_rng(np.random.SeedSequence(2).spawn(2)[0])
    rows = rng.choice(len(y), len(y), replace=False)[210:]
    other = y.copy()
    # Match the intercept while disturbing only the probe's held-back labels.
    other[rows] = other[rows[::-1]]
    models = [PulsePath(n_estimators=1, random_state=2).fit(x, labels) for labels in [y, other]]
    for model in models:
        tree = model.steps_[0].tree
        np.testing.assert_array_equal(tree.cuts, original.steps_[0].tree.cuts)
        np.testing.assert_allclose(tree.values, original.steps_[0].tree.values*(1-model.steps_[0].removed))


@pytest.mark.parametrize("rule", ["box", "line", "add"])
def test_predict_explain_and_replay_validation(rule):
    x = np.random.default_rng(11).normal(size=(777, 8))
    y = np.where(x[:, 0] * x[:, 1] + x[:, 2] - x[:, 3] > 0, "yes", "no")
    m = PulseBoost(n_estimators=42, rule=rule, random_state=2)
    with pytest.raises(NotFittedError):
        m.decision_function(x)
    m.fit(x, y, validation_indices=np.arange(102))
    path = m.estimators_[1]
    assert any(s.challenger is not None for s in path.steps_)
    for i, sub in enumerate(m.estimators_):
        rebuilt = clone(sub).set_params(n_estimators=42).fit(x[102:], y[102:])
        losses = [np.mean(np.logaddexp(0, z) - z*(y[:102] == "yes"))
                  for z in rebuilt.staged_decision_function(x[:102])]
        np.testing.assert_allclose(m.validation_curves_[i], losses)
    base, phi = m.explain(x[:20], reference=x[99])
    np.testing.assert_allclose(base, m.decision_function(x[[99]])[0], atol=1e-12)
    np.testing.assert_allclose(base + phi.sum(axis=1), m.decision_function(x[:20]), atol=1e-12)
    np.testing.assert_array_equal(m.predict(x), m.classes_[m.predict_proba(x).argmax(axis=1)])
    z = _encode(x, path.center_, path.scale_)
    f = np.full(len(x), path.intercept_)
    for i, step in enumerate(path.steps_):
        if step.share:
            assert step.searched and step.bound > 0
            assert i+1 == len(path.steps_) or path.steps_[i+1].searched
        f += step.predict(x, z, f)
    np.testing.assert_allclose(path.decision_function(x), f)


def test_invalid_and_constant_data():
    x, y = np.ones((100, 2)), np.arange(100) % 2
    for p in ({"max_gap": 0}, {"radius": np.nan}, {"rule": "none"}):
        with pytest.raises(ValueError):
            PulseBoost(n_estimators=2, **p).fit(x, y)
    m = PulseBoost(n_estimators=10).fit(x, y)
    assert not any(s.searched for s in m.estimators_[1].steps_)
    np.testing.assert_array_equal(m.explain(x)[1], 0)
