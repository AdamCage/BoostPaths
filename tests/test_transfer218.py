"""Public ProjectedRouteBoost on synthetic data, independent of any benchmark panel."""
from math import comb
import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.utils import get_tags

from boostpaths.fast_routes import CompiledAligned
from boostpaths.projected_paths import ProjectedRouteBoost, path as projected
from boostpaths.scale_paths import ScalePathBoost, trajectory as local


SEED = 11
LIMIT = 8


def _signal(x):
    return (x[:, 0] > -.35) ^ (x[:, 1] > .25) ^ (x[:, 2] > -.45)


def _train():
    rng = np.random.default_rng(218011)
    x = rng.normal(size=(1200, 7))
    x[:, 6] = 4.
    y = np.where(_signal(x) ^ (rng.random(len(x)) < .04), "yes", "no")
    # Field 3 is constant. Non-contiguous groups 0 and 1 bundle two columns each.
    groups = np.array([2, 0, 1, 1, 4, 0, 3])
    return x, y, groups, np.arange(2, len(x), 5)[::-1].copy()


def _probe(n=8):
    # This separate stream never enters fitting, choice of rounds or references.
    return np.random.default_rng(218101).normal(size=(n, 7))


def _bits(a, b):
    x, y = np.asarray(a), np.asarray(b)
    assert (x.shape, x.dtype, x.tobytes()) == (y.shape, y.dtype, y.tobytes())


def _same_path(a, b, j, *, compare_values=False):
    for name in ("validation_curves_", "validation_loss_", "rounds_",
                 "pruning_stats_", "aligned_counts_"):
        _bits(getattr(a, name)[j], getattr(b, name)[j])
    left, right = a.estimators_[j], b.estimators_[j]
    _bits(left[0], right[0])
    _bits(left[2], right[2])
    for u, v in zip(left[1], right[1], strict=True):
        _bits(u, v)
    for t, u in zip(left[3], right[3], strict=True):
        # The final field correction can change leaf responses in all six paths.
        for attr in ("nodes", "routes", "fields", "fanout", "coords"):
            _bits(getattr(t, attr), getattr(u, attr))
        if compare_values:
            _bits(t.values, u.values)


@pytest.mark.parametrize("strength,automatic", [(None, True), (4., False)])
def test_empty_share_reproduces_scaled_model(strength, automatic):
    x, y, groups, val = _train()
    args = dict(n_estimators=5, random_state=SEED, strength=strength)
    options = {} if automatic else dict(groups=groups, validation_indices=val)
    baseline = ScalePathBoost(**args).fit(x, y, **options)
    model = ProjectedRouteBoost(share=(), **args).fit(x, y, **options)
    assert model.recipes_ == baseline.recipes_
    np.testing.assert_array_equal(model.common_probabilities_, np.zeros((6, 4)))
    for attr in ("weights_", "initial_weights_", "field_scatter_", "field_retention_",
                 "field_energy_", "mean_drift_", "rms_shift_", "classes_", "center_"):
        _bits(getattr(model, attr), getattr(baseline, attr))
    for j in range(6):
        _same_path(model, baseline, j, compare_values=True)
    z = _probe()
    _bits(model.decision_function(z), baseline.decision_function(z))
    for a, b in zip(model.explain(z, groups=groups), baseline.explain(z, groups=groups), strict=True):
        _bits(a, b)


@pytest.fixture(scope="module")
def fitted():
    x, y, groups, val = _train()
    params = dict(n_estimators=LIMIT, random_state=SEED, share=(1, 5), basis="prototype",
                  free=True, strength=4.)
    model = clone(ProjectedRouteBoost(**params))
    assert is_classifier(model) and not get_tags(model).classifier_tags.multi_class
    assert model.get_params() == params
    before = [v.copy() for v in (x, y, groups, val)]
    assert model.fit(x, y, groups=groups, validation_indices=val) is model
    for original, after in zip(before, (x, y, groups, val), strict=True):
        _bits(original, after)
    assert model.n_features_in_ == x.shape[1]
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])
    return model


def test_default_single_path_preserves_five_other_routing_maps():
    x, y, groups, val = _train()
    params = dict(n_estimators=4, random_state=SEED)
    kw = dict(groups=groups, validation_indices=val)
    a = ProjectedRouteBoost(**params).fit(x, y, **kw)
    b = ScalePathBoost(**params).fit(x, y, **kw)
    assert a.share == (1,) and a.free and a.basis == "prototype"
    assert a.recipes_[1] == projected.Projected(1, basis="prototype", free=True)
    _bits(a.initial_weights_, a.weights_)
    for j in (0, 2, 3, 4, 5):
        _same_path(a, b, j)
        np.testing.assert_array_equal(a.common_probabilities_[j], 0.)
    assert np.any(a.common_probabilities_[1] > 0.)
    assert not np.array_equal(a.validation_curves_[1], b.validation_curves_[1])


@pytest.mark.parametrize("basis,free,share", [
    ("prototype", True, (1, 5)), ("code", True, [5]), ("code", False, (1,)),
    ("labels", False, (5, 1)),
])
def test_refit_mass_from_mask_posteriors_and_orthogonal_updates(monkeypatch, basis, free, share):
    x, y, groups, val = _train()
    original = projected.integrate
    refits = []

    def observe(ids, fan, g, h, ridge, power, prior, hist, dims, ordinal, unrestricted):
        result = original(ids, fan, g, h, ridge, power, prior, hist, dims, ordinal, unrestricted)
        step, _, _, _, _, posterior = result
        assert unrestricted is free and ordinal == (basis == "labels")
        # Every centered level is H-orthogonal to the intercept before rate/clipping.
        intercept = power*g.sum()/(ridge+power*h.sum())
        assert h @ (step[ids]-intercept) == pytest.approx(0., abs=2e-10)
        if len(g) == len(x):
            masks = range(1 << len(fan)) if free else [(1 << j)-1 for j in range(len(fan)+1)]
            assert len(posterior) == len(masks) and np.min(posterior) >= 0.
            assert posterior.sum() == pytest.approx(1., abs=2e-13)
            refits.append([sum(p for m, p in zip(masks, posterior, strict=True) if m & (1 << j))
                           for j in range(4)])
        return result

    monkeypatch.setattr(projected, "integrate", observe)
    m = ProjectedRouteBoost(n_estimators=4, random_state=SEED, basis=basis, free=free, share=share)
    m.fit(x, y, groups=groups, validation_indices=val)
    mass = m.common_probabilities_
    assert mass.shape == (6, 4) and np.all((mass >= 0.) & (mass <= 1.+1e-13))
    offset = 0
    for i, n in enumerate(m.rounds_):
        if i not in share:
            np.testing.assert_array_equal(mass[i], 0.)
            continue
        assert m.recipes_[i] == projected.Projected(i, basis=basis, free=free)
        expected = np.mean(refits[offset:offset+n], axis=0)
        np.testing.assert_allclose(mass[i], expected, atol=1e-13, rtol=0.)
        assert np.any(mass[i] > 0.)
        if not free:
            assert np.all(np.diff(mass[i]) <= 1e-13)
        offset += n
    assert offset == len(refits)


def test_explicit_validation_horizons_and_smoothed_weight_stationarity(fitted):
    # Refit the chosen prefixes on the inner training rows alone. No outer scores
    # or cached margins from the model supply this independent KL gradient check.
    x, labels, _, val = _train()
    y = (labels == "yes").astype(float)
    tr = np.setdiff1d(np.arange(len(y)), val)
    encoded = local.prepare(x[tr], 96)
    validation = local._encode(x[val], encoded[1])
    columns = []
    for i, spec in enumerate(fitted.recipes_):
        curve = fitted.validation_curves_[i]
        assert len(curve) == LIMIT
        # The validation posterior over prefixes has prior proportional to 1/(20+t).
        mass = np.exp(-len(val)*(curve-curve.min()))/(20+np.arange(1, LIMIT+1))
        n = 1 + np.searchsorted(np.cumsum(mass), mass.sum()/2)
        assert fitted.rounds_[i] == n == len(fitted.estimators_[i][3])
        train = projected.train if i in (1, 5) else local.train
        fit = train(encoded, y[tr], SEED+i, int(n), spec)[0]
        logits = local.predict(fit, validation)
        columns.append(logits)
        loss = np.mean(np.logaddexp(0., logits)-y[val]*logits)
        assert loss == pytest.approx(fitted.validation_loss_[i], abs=2e-13)
        assert fitted.validation_loss_[i] == curve[n-1]
    assert np.min(fitted.rounds_) < LIMIT
    w = fitted.weights_
    assert np.all(w > 0.) and w.sum() == pytest.approx(1.)
    prior = .95*fitted.initial_weights_ + .05/6
    design = np.column_stack(columns)
    gradient = design.T @ (expit(design @ w)-y[val]) + fitted.strength*np.log(w/prior)
    assert np.ptp(gradient) < 1e-7
    assert np.max(abs(w-fitted.initial_weights_)) > 1e-4


def test_nonlinear_signal_and_no_batch_dependence(fitted):
    z = _probe(640)
    raw = fitted.decision_function(z)
    p = fitted.predict_proba(z)
    np.testing.assert_allclose(p, np.column_stack((expit(-raw), expit(raw))), rtol=0., atol=1e-14)
    np.testing.assert_array_equal(fitted.predict(z), np.where(raw > 0, "yes", "no"))
    assert ((raw > 0) == _signal(z)).mean() > .90
    assert {item["family"] for i in fitted.share for t in fitted.estimators_[i][3]
            for item in t.describe()} & {"three", "four"}
    assert fitted.field_energy_[3] == fitted.field_scatter_[3] == 0.
    assert fitted.field_retention_.shape == (5,)
    assert np.all((fitted.field_retention_ >= 0.) & (fitted.field_retention_ <= 1.))
    assert abs(fitted.mean_drift_) < 1e-12 and fitted.rms_shift_ > 0.
    # Appending unrelated extreme rows or changing the unused field cannot
    # affect the original scores. The first call never calibrates future calls.
    changed = z.copy()
    changed[:, 6] = 100.
    _bits(fitted.decision_function(changed), raw)
    _bits(fitted.decision_function(np.vstack((1.e6*z, z[::-1])))[len(z):][::-1], raw)
    _bits(fitted.decision_function(z[:1]), raw[:1])


def test_group_game_exact_after_compilation_and_pickle(fitted):
    x, _, groups, _ = _train()
    ref = x[5]
    z = np.vstack((ref, _probe()))
    n = len(np.unique(groups))
    masks = np.arange(1 << n)[:, None] & (1 << groups)
    hybrids = np.where(masks[:, None, :], z[None, :, :], ref)
    game = fitted.decision_function(hybrids.reshape(-1, z.shape[1])).reshape(1 << n, len(z))
    expected = np.zeros((len(z), n))
    for j in range(n):
        bit = 1 << j
        for coalition in range(1 << n):
            if not coalition & bit:
                expected[:, j] += ((game[coalition | bit]-game[coalition])
                                   / (n*comb(n-1, coalition.bit_count())))
    compiled = CompiledAligned().capture(fitted)
    assert len(compiled.origins_) > z.shape[1]  # adjusted coordinate maps actually exercised
    restored = pickle.loads(pickle.dumps(fitted))
    _bits(restored.common_probabilities_, fitted.common_probabilities_)
    for m in (fitted, restored, compiled, pickle.loads(pickle.dumps(compiled))):
        for method in ("decision_function", "predict_proba", "predict"):
            _bits(getattr(m, method)(z), getattr(fitted, method)(z))
        base, phi = m.explain(z, reference=ref, groups=groups)
        np.testing.assert_allclose(base, game[0], rtol=0., atol=1e-12)
        np.testing.assert_allclose(phi, expected, rtol=0., atol=1e-12)
        np.testing.assert_allclose(base+phi.sum(axis=1), game[-1], rtol=0., atol=1e-12)
        np.testing.assert_array_equal(phi[:, 3], 0.)
        np.testing.assert_array_equal(phi[0], 0.)


def test_refit_and_constant_data_do_not_reuse_mass():
    x, y, groups, val = _train()
    m = ProjectedRouteBoost(share=(1, 5), n_estimators=1).fit(x, y, groups=groups,
                                                               validation_indices=val)
    np.testing.assert_array_equal(m.rounds_, np.ones(6))
    assert m.common_probabilities_[[1, 5]].sum() > 0.
    snap = CompiledAligned().capture(m)
    z = _probe()
    before = m.decision_function(z)
    const = np.ones((8, 2))
    m.set_params(share=(1,), strength=4.).fit(const, np.tile([-8, 12], 4))
    np.testing.assert_array_equal(m.common_probabilities_, np.zeros((6, 4)))
    np.testing.assert_array_equal(m.classes_, [-8, 12])
    np.testing.assert_array_equal(m.predict_proba(const), .5)
    np.testing.assert_array_equal(m.explain(const)[1], 0.)
    _bits(snap.decision_function(z), before)


@pytest.mark.parametrize("kw", [
    dict(share=None), dict(share=1), dict(share=(0,)), dict(share=(1, 5, 1)),
    dict(share=(True,)), dict(share=[5.]), dict(share=(1, 3)), dict(basis="local"),
    dict(basis=None), dict(free=1), dict(random_state=-1), dict(random_state=True),
    dict(n_estimators=0), dict(n_estimators=1.5), dict(n_estimators=False),
    dict(strength=False), dict(strength=0), dict(strength=np.inf), dict(strength=np.nan),
])
def test_bad_options(kw):
    with pytest.raises(ValueError):
        ProjectedRouteBoost(n_estimators=1).set_params(**kw).fit(*_train()[:2])


def test_fitted_state_shapes_and_split_errors(fitted):
    x, y, groups, val = _train()
    m = clone(fitted)
    assert not hasattr(m, "common_probabilities_")
    with pytest.raises(NotFittedError):
        m.decision_function(x)
    with pytest.raises(NotFittedError):
        CompiledAligned().capture(m)
    for invalid in (val[:0], [-1], [1, 1], [len(x)], [1.5], np.flatnonzero(y == "no")):
        with pytest.raises(ValueError):
            m.fit(x, y, validation_indices=invalid)
    for bad in (groups+1, groups[:-1], groups.astype(float)):
        with pytest.raises(ValueError, match="field"):
            m.fit(x, y, groups=bad)
    for labels in (np.ones(len(x)), np.arange(len(x)) % 3, x[:, 0]):
        with pytest.raises(ValueError):
            m.fit(x, labels)
    with pytest.raises(ValueError):
        fitted.explain(x[:2], reference=x[0, :-1], groups=groups)
    with pytest.raises(ValueError):
        fitted.predict_proba(x[:, :-1])
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        m.fit(x, y)
