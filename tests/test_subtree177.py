"""Cross-check the actual fitted predictor, its schedules, and grouped raw-feature attributions."""
from math import comb
import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone

from boostpaths.compiled_fork import CompiledFork
from boostpaths.ladder_fork import LadderForkBoost
from boostpaths.mixed_subtree import MixedSubtreeBoost, PROFILES, schedule_for
from boostpaths.regularized_subtree import RegularizedSubtreeBoost, tuning
from boostpaths.subtree import SubtreeBoost
from boostpaths.subtree_kernel import integrate


def sample(n=420):
    x = np.random.default_rng(42).standard_normal((n, 6))
    y = np.where(x[:, 0]*x[:, 1]+.3*x[:, 3] > 0., "yes", "no")
    return x, y


@pytest.mark.parametrize("model", [
    SubtreeBoost(n_estimators=5), SubtreeBoost(n_estimators=5, pruning="local", prior=.32),
    RegularizedSubtreeBoost(n_estimators=5, power=.5),
    MixedSubtreeBoost(n_estimators=5), MixedSubtreeBoost(n_estimators=5, schedule="mixed")])
def test_exact_group_game_and_compiled(model):
    x, y = sample()
    g = np.array([3, 0, 2, 1, 0, 2])
    kw = dict(groups=g) if "threshold" in model.get_params() else {}
    m = clone(model).fit(x, y, **kw)
    z = x[:9]
    ref = x[101]
    b, phi = m.explain(z, reference=ref, groups=g)
    c = pickle.loads(pickle.dumps(CompiledFork().capture(m)))
    np.testing.assert_array_equal(m.decision_function(z), c.decision_function(z))
    np.testing.assert_array_equal(c.explain(z, reference=ref, groups=g)[1], phi)
    values = np.stack([m.decision_function(np.where((1 << g)&mask, z, ref)) for mask in range(16)])
    np.testing.assert_allclose(b, values[0], atol=2e-13)
    for j in range(4):
        expected = sum((values[i+(1 << j)]-values[i])/(4*comb(3, i.bit_count()))
                       for i in range(16) if not i & (1 << j))
        np.testing.assert_allclose(phi[:, j], expected, atol=2e-13, rtol=0.)
    np.testing.assert_allclose(values[-1], b+phi.sum(1), atol=2e-13)
    np.testing.assert_array_equal(c.predict(z), m.predict(z))


@pytest.mark.parametrize("n", (6, 340))
def test_no_split(n):
    x = np.ones((n, 4))
    y = np.arange(n)%2
    m = MixedSubtreeBoost(n_estimators=3).fit(x, y)
    assert not np.any(m.pruning_stats_)
    assert not np.any(m.explain(x)[1])
    np.testing.assert_allclose(m.predict_proba(x), .5)


@pytest.mark.parametrize("schedule", PROFILES)
def test_individual_trajectories(schedule):
    x, y = sample()
    val = np.arange(60)
    kw = dict(random_state=7, n_estimators=6)
    m = MixedSubtreeBoost(schedule=schedule, threshold=0, allowance=0, **kw).fit(x, y, validation_indices=val)
    for p in set(PROFILES[schedule]):
        c = SubtreeBoost(power=p, **kw) if p else LadderForkBoost(**kw)
        c.fit(x, y, validation_indices=val)
        for k in np.flatnonzero(m.powers_ == p):
            np.testing.assert_array_equal(c.validation_curves_[k], m.validation_curves_[k])
            assert c.rounds_[k] == m.rounds_[k]
            for a, b in zip(c.estimators_[k][-1], m.estimators_[k][-1], strict=True):
                for key in ("nodes", "routes", "fanout", "values"):
                    np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        if schedule != "mixed":
            np.testing.assert_array_equal(c.decision_function(x), m.decision_function(x))


@pytest.mark.parametrize("n,expected", [(4096, "half"), (4097, "mixed")])
def test_boundary(n, expected):
    assert schedule_for("adaptive", n) == expected
    x, y = sample(n)
    m = MixedSubtreeBoost(n_estimators=2).fit(x, y)
    assert m.schedule_ == expected
    assert abs(m.mean_drift_) < 1e-10
    assert np.allclose(m.threshold_, .65*np.sqrt(1500/n))
    if n == 4096:
        other = RegularizedSubtreeBoost(power=.5, n_estimators=2).fit(x, y)
        np.testing.assert_array_equal(other.decision_function(x), m.decision_function(x))
    m.set_params(threshold=0.).fit(x, y)
    assert not hasattr(m, "field_energy_")


@pytest.mark.parametrize("model", [SubtreeBoost(power=0), SubtreeBoost(pruning="none", power=.4),
    SubtreeBoost(prior=1), SubtreeBoost(prior=True), SubtreeBoost(prior=0), SubtreeBoost(power=np.nan),
    SubtreeBoost(pruning="missing"), SubtreeBoost(random_state=-1), MixedSubtreeBoost(schedule="bad"),
    MixedSubtreeBoost(allowance=np.inf), RegularizedSubtreeBoost(threshold=-.1),
    MixedSubtreeBoost(n_estimators=False)])
def test_bad_options(model):
    with pytest.raises(ValueError):
        model.fit(*sample())


@pytest.mark.parametrize("nested", [False, True])
def test_surrogate_direction(nested):
    rng = np.random.default_rng(177)
    for _ in range(80):
        ids = rng.integers(12, size=160)
        f = rng.normal(0., 4., len(ids))
        y = rng.integers(2, size=len(ids))
        p = expit(f)
        g, h = y-p, np.maximum(p*(1-p), 1e-6)
        raw, *_ = integrate(ids, np.array([2,3,2]), g, h, 2., .7, .4, nested)
        step = raw[ids]
        assert g@step >= h@(step**2)-1e-12
        scale = min(1., 4./np.max(np.abs(raw)))
        z = f+.25*scale*step
        assert np.sum(np.logaddexp(0., z)-y*z) <= np.sum(np.logaddexp(0., f)-y*f)+1e-12


def test_tuning():
    assert tuning(1200, 200, .0005, 1.5, .65) == (.0075, .65)
    assert tuning(6000, 4000, .0005, 1.5, .65) == (.0005, .325)
