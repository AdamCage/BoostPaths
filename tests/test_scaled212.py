"""Public ScalePathBoost, cached assembly and the fixed-reference group game."""
from math import comb
import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.utils import get_tags

from boostpaths.aligned_routes import AlignedRouteBoost
from boostpaths.fast_routes import CompiledAligned
from boostpaths.route_rules import regions
from boostpaths.scale_paths import Recipe, ScalePathBoost
from boostpaths.scale_paths.ensemble import Fitter
from boostpaths.subtree_trace import trace


PLAIN = tuple(Recipe(i) for i in range(6))
SCALED = tuple(Recipe(i, scale=i in (1, 5)) for i in range(6))
EXTRA = SCALED[:4] + (Recipe(1, scale=True, draws=1.), SCALED[5])
PARAMS = dict(n_estimators=5, random_state=8)


def sample():
    rng = np.random.default_rng(212)
    x = rng.normal(size=(808, 7))
    signal = ((x[:, [0, 1, 3]] > [-.45, -.3, -.35]).sum(axis=1) % 2).astype(bool)
    y = np.where(signal ^ (rng.random(len(x)) < .07), "on", "off")
    return x[:800], y[:800], x[800:], np.array([3, 0, 1, 2, 1, 0, 2])


def bits(actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes()


def same_model(model, other, z, groups):
    for name in ("center_", "classes_", "weights_", "rounds_", "validation_loss_",
                 "pruning_stats_", "aligned_counts_", "field_retention_", "field_energy_",
                 "field_scatter_", "rms_shift_", "mean_drift_"):
        bits(getattr(model, name), getattr(other, name))
    for a, b in zip(model.validation_curves_, other.validation_curves_, strict=True):
        bits(a, b)
    for left, right in zip(model.estimators_, other.estimators_, strict=True):
        bits(left[0], right[0])
        bits(left[2], right[2])
        for a, b in zip(left[1], right[1], strict=True):
            bits(a, b)
        for t, u in zip(left[3], right[3], strict=True):
            for field in ("nodes", "routes", "fields", "fanout", "coords", "values"):
                bits(getattr(t, field), getattr(u, field))
    bits(model.decision_function(z), other.decision_function(z))
    bits(model.predict_proba(z), other.predict_proba(z))
    bits(model.predict(z), other.predict(z))
    bits(model.explain(z, groups=groups)[1], other.explain(z, groups=groups)[1])


@pytest.mark.parametrize("auto", [True, False])
def test_plain_profile_reproduces_aligned(auto):
    x, y, z, groups = sample()
    fit = {} if auto else dict(validation_indices=np.arange(0, len(x), 5), groups=groups)
    ref = AlignedRouteBoost(**PARAMS).fit(x, y, **fit)
    m = ScalePathBoost(**PARAMS, recipes=PLAIN).fit(x, y, **fit)
    same_model(m, ref, z, groups)
    bits(m.initial_weights_, m.weights_)
    assert m.aligned_counts_.sum() > 0 and m.rms_shift_ > 0.


@pytest.fixture(scope="module", params=[(None, None), (EXTRA, 4.)])
def fitted(request):
    x, y, z, groups = sample()
    recipes, strength = request.param
    opts = dict(PARAMS, recipes=recipes, strength=strength)
    model = clone(ScalePathBoost(**opts))
    assert is_classifier(model) and not get_tags(model).classifier_tags.multi_class
    assert model.get_params() == opts
    assert model.fit(x, y, groups=groups, validation_indices=np.arange(0, len(x), 5)) is model
    assert model.recipes_ == (SCALED if recipes is None else recipes)
    assert not hasattr(clone(model), "estimators_")
    np.testing.assert_array_equal(model.classes_, ["off", "on"])
    assert model.n_features_in_ == z.shape[1]
    assert len(model.estimators_) == 6 and model.pruning_stats_.shape == (6, 4)
    assert np.min(model.weights_) >= 0. and model.weights_.sum() == pytest.approx(1.)
    for i, n in enumerate(model.rounds_):
        assert len(model.estimators_[i][3]) == n <= len(model.validation_curves_[i])
        assert model.validation_curves_[i][n-1] == model.validation_loss_[i]
    return model, z, groups


def test_trace_regions_labels(fitted):
    model, z, _ = fitted
    logit = model.decision_function(z)
    p = model.predict_proba(z)
    np.testing.assert_allclose(p, np.column_stack((expit(-logit), expit(logit))), atol=1e-14)
    np.testing.assert_array_equal(model.predict(z), np.where(logit > 0, "on", "off"))
    base, parts = trace(model, z[0])
    assert len(parts) == model.rounds_.sum()
    assert base + sum(t.contribution for t in parts) == pytest.approx(logit[0], abs=1e-12)
    assert any(len(d.columns) > 1 for t in parts for d in t.decisions)
    for t in parts:
        address = 0
        for d in t.decisions:
            assert d.parent == address
            boxes = regions(model, t.path, t.tree, d.depth, d.parent)
            box, = (r for r in boxes if r.contains(z[0]))
            assert box.branch == d.branch
            address = address*d.arity + box.branch
        assert address == t.address
        assert t.increment == model.estimators_[t.path][3][t.tree].values[address]


def test_snapshot_pickle_and_group_game(fitted):
    model, z, groups = fitted
    snapshot = CompiledAligned().capture(model)
    assert len(snapshot.origins_) > z.shape[1]
    for obj in (pickle.loads(pickle.dumps(model)), snapshot, pickle.loads(pickle.dumps(snapshot))):
        for method in ("decision_function", "predict_proba", "predict"):
            bits(getattr(obj, method)(z), getattr(model, method)(z))
        for g in (None, groups):
            base, phi = obj.explain(z, reference=z[0], groups=g)
            b, contributions = model.explain(z, reference=z[0], groups=g)
            bits(base, b)
            bits(phi, contributions)
            np.testing.assert_array_equal(phi[0], 0.)
            np.testing.assert_allclose(base + phi.sum(axis=1), model.decision_function(z),
                                       rtol=0., atol=1e-12)
    d = int(groups.max()) + 1
    hybrids = np.stack([np.where(mask & (1 << groups), z, z[0]) for mask in range(1 << d)])
    game = model.decision_function(hybrids.reshape(-1, z.shape[1])).reshape(1 << d, len(z))
    base, phi = snapshot.explain(z, reference=z[0], groups=groups)
    np.testing.assert_allclose(game[0], base, atol=1e-12, rtol=0.)
    for j in range(d):
        bit = 1 << j
        expected = sum((game[k | bit] - game[k]) / (d * comb(d-1, k.bit_count()))
                       for k in range(1 << d) if not k & bit)
        np.testing.assert_allclose(phi[:, j], expected, atol=1e-12, rtol=0.)


def test_cached_paths_independent_projections_and_joint_validation():
    x, labels, z, groups = sample()
    classes, y = np.unique(labels, return_inverse=True)
    va = np.arange(0, len(x), 5)
    tr = np.setdiff1d(np.arange(len(x)), va)
    fitter = Fitter(x, y, tr, va, PARAMS["random_state"], PARAMS["n_estimators"])
    paths = [fitter.path(r, i, margin=True) for i, r in enumerate(EXTRA)]
    original = [t.values.copy() for p in paths for t in p.fit[3]]

    def assemble(strength):
        model = ScalePathBoost(**PARAMS, recipes=EXTRA, strength=strength)
        return fitter.assemble(model, paths, groups, classes, EXTRA, copy=True)

    a = assemble(None)
    initial = a.decision_function(z).copy()
    b = assemble(4.)
    assert a.rms_shift_ > 0. and b.rms_shift_ > 0.
    assert not np.array_equal(a.weights_, b.weights_)
    bits(a.weights_, b.initial_weights_)
    bits(a.decision_function(z), initial)
    public = clone(b).fit(x, labels, groups=groups, validation_indices=va)
    same_model(b, public, z, groups)
    # Verify that joint weighting uses validation margins at the selected horizons.
    matrix = np.column_stack([p.margin for p in paths])
    losses = np.logaddexp(0., matrix*(1.-2.*y[va, None])).mean(axis=0)
    np.testing.assert_allclose(losses, b.validation_loss_, rtol=0., atol=1e-14)
    prior = .95*a.weights_ + .05/6
    grad = matrix.T @ (expit(matrix @ b.weights_)-y[va]) + 4.*np.log(b.weights_/prior)
    assert np.ptp(grad) < 1e-8

    def leaves(fits):
        return [t.values for _, _, _, tables in fits for t in tables]

    # Only the leaf arrays are mutated by projection. Structural arrays may be shared.
    snapshot = CompiledAligned().capture(b)
    expected = b.decision_function(z).copy()
    for before, source, first, second in zip(original, leaves([p.fit for p in paths]),
                                              leaves(a.estimators_), leaves(b.estimators_), strict=True):
        bits(before, source)
        assert not np.shares_memory(first, source) and not np.shares_memory(second, source)
        assert not np.shares_memory(first, second)
        second += 1.
    bits(a.decision_function(z), initial)
    bits(snapshot.decision_function(z), expected)
    same_model(assemble(4.), public, z, groups)
    with pytest.raises(ValueError, match="Six paths"):
        fitter.assemble(a, paths[:-1], groups, classes, EXTRA, copy=True)
    with pytest.raises(ValueError, match="grids"):
        fitter.path(Recipe(0, bins=32), 0)


@pytest.mark.parametrize("bins", [2, 256])
def test_custom_grid_and_repeated_recipes(bins):
    x, y, z, _ = sample()
    recipe = Recipe(3, scale=True, nested=False, bins=bins, rate=.1, prior=.4, penalty=0.)
    model = ScalePathBoost(n_estimators=2, recipes=[recipe]*6).fit(x, y)
    for _, cuts, sizes, _ in model.estimators_:
        np.testing.assert_array_equal(sizes, [bins]*x.shape[1])
        assert all(len(c) == bins-1 for c in cuts)
    bits(CompiledAligned().capture(model).decision_function(z), model.decision_function(z))


def test_minimum_flat_and_reuse():
    x = np.ones((6, 2))
    y = np.repeat([-9, 17], 3)
    m = ScalePathBoost(n_estimators=1, strength=4.).fit(x, y)
    c = CompiledAligned().capture(m)
    np.testing.assert_array_equal(c.classes_, [-9, 17])
    np.testing.assert_array_equal(c.predict_proba(x), .5)
    np.testing.assert_array_equal(c.explain(x)[1], 0.)
    assert not m.aligned_counts_.any() and not m.pruning_stats_.any()
    m.fit(*sample()[:2])
    np.testing.assert_array_equal(c.predict_proba(x), .5)


@pytest.mark.parametrize("kw", [
    dict(n_estimators=True), dict(n_estimators=0), dict(random_state=-1), dict(random_state=3.1),
    dict(strength=np.nan), dict(strength=np.inf), dict(strength=False), dict(strength=0.),
    dict(recipes=PLAIN[:5]), dict(recipes=tuple(range(6))),
])
def test_bad_options(kw):
    with pytest.raises(ValueError):
        ScalePathBoost(**kw).fit(*sample()[:2])


@pytest.mark.parametrize("bad", [
    Recipe(-1), Recipe(6), Recipe(True), Recipe(2, scale=True), Recipe(2, nested=False),
    Recipe(3, draws=.49), Recipe(1, draws=1.1), Recipe(0, bins=32), Recipe(5, scale=1),
    Recipe(1, power=0.), Recipe(4, power=np.nan), Recipe(0, prior=1.), Recipe(3, rate=-1.),
    Recipe(1, penalty=np.inf), Recipe(3, nested=0),
])
def test_bad_recipe(bad):
    with pytest.raises(ValueError, match="recipe"):
        ScalePathBoost(recipes=PLAIN[:5]+(bad,)).fit(*sample()[:2])


def test_invalid_fit_inputs():
    x, y, _, groups = sample()
    m = ScalePathBoost(n_estimators=1)
    with pytest.raises(NotFittedError):
        CompiledAligned().capture(m)
    with pytest.raises(NotFittedError):
        m.explain(x)
    for va in ([1, 1], [-1], [len(x)], [1.5], [], np.flatnonzero(y == "off")):
        with pytest.raises(ValueError):
            m.fit(x, y, validation_indices=va)
    for g in (groups+1, groups[:-1], groups.astype(float)):
        with pytest.raises(ValueError, match="field"):
            m.fit(x, y, groups=g)
    for target in (np.ones(len(x)), np.arange(len(x)) % 3, x[:, 0]):
        with pytest.raises(ValueError):
            m.fit(x, target)
    with pytest.raises(ValueError):
        m.fit(x[:5], y[:5])
    x[0, 0] = np.inf
    with pytest.raises(ValueError):
        m.fit(x, y)
