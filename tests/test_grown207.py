"""Integration checks for the grown support search and the original six paths."""
from math import comb
import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.utils import get_tags

from boostpaths.aligned_routes import AlignedRouteBoost
from boostpaths.contrast_kernel import bin_columns
from boostpaths.fast_routes import CompiledAligned
from boostpaths.fork_table import coordinates
from boostpaths.grown_routes import GrowingRouteBoost
from boostpaths.grown_routes.search import align_step
from boostpaths.ladder_fork import settings
from boostpaths.pathcontrast import path_weights
from boostpaths.route_profiles import SHARED
from boostpaths.subtree_trace import trace


def sample(n=1440):
    rng = np.random.default_rng(207)
    x = rng.normal(size=(n, 6))
    high = x[:, [0, 1, 2, 4]] > [-.50, -.35, -.30, -.48]
    y = np.where(high.sum(axis=1) % 2 == 0, "red", "blue")
    return x, y, np.arange(6) % 4


def same_fit(a, b, x):
    for key in ("rounds_", "weights_", "aligned_counts_", "validation_loss_",
                "center_", "classes_", "field_retention_", "pruning_stats_"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    for ca, cb in zip(a.validation_curves_, b.validation_curves_, strict=True):
        np.testing.assert_array_equal(ca, cb)
    np.testing.assert_array_equal(a.decision_function(x), b.decision_function(x))


@pytest.mark.parametrize("mode", ["off", "coarse", "refine"])
def test_parent_controls(mode):
    x, y, groups = sample()
    options = dict(validation_indices=np.arange(0, len(x), 5), groups=groups)
    params = dict(n_estimators=7, random_state=8, alignment=mode)
    old = AlignedRouteBoost(**params).fit(x, y, **options)
    new = GrowingRouteBoost(**params).fit(x, y, **options)
    same_fit(old, new, x)
    np.testing.assert_array_equal(old.explain(x[:3], groups=groups)[1],
                                  new.explain(x[:3], groups=groups)[1])


@pytest.mark.parametrize("mode", ["grow", "hybrid"])
def test_small_pilot_reproduces_unchanged_schedule(mode):
    # Fewer than 64 rows in each half on both selection and refit.
    x, y, groups = sample(120)
    old = AlignedRouteBoost(n_estimators=9, alignment="off").fit(x, y, groups=groups)
    new = GrowingRouteBoost(n_estimators=9, alignment=mode).fit(x, y, groups=groups)
    assert not new.aligned_counts_.any()
    same_fit(old, new, x)


@pytest.fixture(scope="module", params=["grow", "hybrid"])
def fit(request):
    x, y, groups = sample()
    params = dict(n_estimators=10, random_state=8, alignment=request.param)
    m = clone(GrowingRouteBoost(**params))
    assert m.get_params() == params and is_classifier(m)
    assert not get_tags(m).classifier_tags.multi_class
    valid = np.arange(1200, len(x))
    assert m.fit(x, y, validation_indices=valid, groups=groups) is m
    return m, x, y, groups, valid


def test_paths_and_first_refit_maps(fit):
    m, x, y, groups, valid = fit
    repeat = clone(m).fit(x, y, validation_indices=valid, groups=groups)
    same_fit(m, repeat, x)
    assert len(m.estimators_) == 6 and m.rules_ == SHARED
    assert m.pruning_stats_.shape == (6, 4)
    np.testing.assert_array_equal(m.rounds_, path_weights(m.validation_curves_, len(valid))[0])
    np.testing.assert_allclose(m.weights_.sum(), 1., atol=1e-12, rtol=0.)
    assert (m.weights_ >= 0).all() and m.aligned_counts_.sum() > 0
    grid, cuts = bin_columns(x, m.max_bins)
    target = (y == m.classes_[1]).astype(int)
    for i, (bias, edges, sizes, trees) in enumerate(m.estimators_):
        assert len(trees) == m.rounds_[i] <= len(m.validation_curves_[i]) <= m.n_estimators
        assert m.validation_loss_[i] == m.validation_curves_[i][len(trees) - 1]
        for expected, actual in zip(cuts, edges, strict=True):
            np.testing.assert_array_equal(expected, actual)
        canonical = coordinates(sizes)
        changed = [j for j, t in enumerate(trees) if not np.array_equal(t.coords, canonical)]
        assert len(changed) == m.aligned_counts_[i]
        assert all(SHARED[i].fraction and j % SHARED[i].period == 0 for j in changed)
        if SHARED[i].fraction:
            seed = m.random_state + i
            cols = np.random.default_rng(seed).permutation(x.shape[1])
            rows = np.random.default_rng([seed, 189]).permutation(len(x))[:len(x)//2]
            p = expit(np.full(len(y), bias))
            expected = align_step(grid, sizes, canonical, cols, rows, target - p, p * (1. - p),
                                  settings("ladder")[i][1], m.alignment)
            np.testing.assert_array_equal(trees[0].coords, expected)


def test_restored_models_and_compilation(fit):
    model, _, _, groups, _ = fit
    z, _, _ = sample(1460)
    z = z[-5:]
    snapshot = CompiledAligned().capture(model)
    assert len(snapshot.origins_) > z.shape[1]
    raw = model.decision_function(z)
    for obj in (pickle.loads(pickle.dumps(model)), snapshot, pickle.loads(pickle.dumps(snapshot))):
        for method in ("decision_function", "predict_proba", "predict"):
            np.testing.assert_array_equal(getattr(obj, method)(z), getattr(model, method)(z))
        for g in (None, groups):
            base, phi = obj.explain(z, reference=z[0], groups=g)
            original, expected = model.explain(z, reference=z[0], groups=g)
            assert base == original
            np.testing.assert_array_equal(phi, expected)
            np.testing.assert_array_equal(phi[0], np.zeros(phi.shape[1]))
            np.testing.assert_allclose(base + phi.sum(axis=1), raw, rtol=0., atol=1e-12)
    bias, parts = trace(model, z[1])
    np.testing.assert_allclose(bias + sum(t.contribution for t in parts), raw[1], rtol=0., atol=1e-12)


def test_grouped_game(fit):
    m, x, _, groups, _ = fit
    z, ref = x[:3], x[17]
    d = int(groups.max()) + 1
    base, phi = m.explain(z, groups=groups, reference=ref)
    hybrids = np.stack([np.where((1 << groups) & k, z, ref) for k in range(1 << d)])
    game = m.decision_function(hybrids.reshape(-1, x.shape[1])).reshape(1 << d, len(z))
    np.testing.assert_allclose(game[0], base, atol=1e-12, rtol=0.)
    for j in range(d):
        bit = 1 << j
        expected = sum((game[k | bit] - game[k]) / (d * comb(d - 1, k.bit_count()))
                       for k in range(1 << d) if not k & bit)
        np.testing.assert_allclose(phi[:, j], expected, atol=1e-12, rtol=0.)


@pytest.mark.parametrize("params", [dict(alignment="other"), dict(n_estimators=False),
                                    dict(n_estimators=0), dict(random_state=-1), dict(random_state=1.5)])
def test_invalid_options(params):
    x, y, _ = sample(80)
    with pytest.raises(ValueError):
        GrowingRouteBoost(**params).fit(x, y)


def test_input_checks():
    x, y, groups = sample(80)
    m = GrowingRouteBoost(n_estimators=4)
    assert m.alignment == "grow"
    with pytest.raises(NotFittedError):
        m.explain(x)
    with pytest.raises(ValueError, match="field"):
        m.fit(x, y, groups=groups + 1)
    with pytest.raises(ValueError, match="validation"):
        m.fit(x, y, validation_indices=[0, 0])
    with pytest.raises(ValueError, match="binary"):
        m.fit(x, np.arange(len(y)) % 3)
    with pytest.raises(ValueError):
        m.fit(x[:5], y[:5])
    x[1, 1] = np.nan
    with pytest.raises(ValueError):
        m.fit(x, y)
