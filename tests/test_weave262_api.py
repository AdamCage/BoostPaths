"""Synthetic end-to-end checks for WeaveBoost and its single-path estimator."""
from itertools import permutations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.strand_paths import StrandBoost
from boostpaths.weave_paths import WeaveBoost, WeavePath


PARAMS = dict(n_estimators=6, patience=2, random_state=262031, feature_fraction=.7)


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(262039)
    n, m = 480, 144
    size = n+m+7
    high = rng.integers(31, size=size)
    low = rng.integers(5, size=size)
    flag = rng.integers(2, size=size)
    noise = rng.normal(size=size)
    x = np.column_stack((high, low, flag, noise))
    margin = (2.*(high % 2)-1.)*1.65 + 1.5*((low < 2) ^ flag) + noise - .75
    y = np.where(margin + rng.normal(size=size) > 0, 11, -4)
    # Three rows per entity. Two identical profiles bridge three entities
    # transitively inside each role. No identifiers overlap across roles.
    ids = 23*(np.arange(size)//3)-1200
    for start in (0, n):
        x[start+3] = x[start+2]
        x[start+6] = x[start+5]
    query = x[n+m:].copy()
    query[0, :2] = [-10., 90.]
    query[1, 0], query[2, 1] = 900., -100.
    kw = dict(cats=[0, 1, 2], entities=ids[:n], validation_entities=ids[n:n+m],
              eval_set=(x[n:n+m], y[n:n+m]))
    return x[:n], y[:n], kw, query


@pytest.fixture(scope="module")
def family(panel):
    x, y, kw, _ = panel
    return WeaveBoost(**PARAMS).fit_family(x, y, **kw)


def _permutation_shapley(model, x, refs, groups):
    """Intervene on whole fields and average marginal logits over all orders."""
    groups = np.asarray(groups)
    p = int(groups.max())+1
    orders = np.asarray(list(permutations(range(p))))
    ranks = np.argsort(orders, axis=1)
    include = ranks[:, None, groups] < np.arange(p+1)[None, :, None]
    hybrids = np.where(include[:, :, None, None, :], x[None, None, :, None, :],
                       refs[None, None, None, :, :])
    raw = model.decision_function(hybrids.reshape(-1, x.shape[1]))
    game = raw.reshape(len(orders), p+1, len(x), len(refs)).mean(axis=-1)
    phi = np.zeros((len(x), p))
    for order, deltas in zip(orders, np.diff(game, axis=1), strict=True):
        phi[:, order] += deltas.T/len(orders)
    return game[0, 0, 0], phi


def _whole_groups(folds, k):
    assert np.all(folds[:9] == folds[0])
    assert np.all(folds.reshape(-1, 3) == folds[::3, None])
    counts = np.bincount(np.r_[folds[0], folds[9::3]], minlength=k)
    assert len(counts) == k and np.ptp(counts) <= 1


def test_family_clone_classification_and_deployment(panel, family):
    x, y, kw, query = panel
    assert set(family) == {"strand", "tree", "diagonal", "single"}
    model = family["strand"]
    fresh = clone(model)
    assert fresh.get_params() == model.get_params()
    with pytest.raises(NotFittedError):
        fresh.decision_function(query)
    assert fresh.fit(x, y, **kw) is fresh
    raw = model.decision_function(query)
    np.testing.assert_array_equal(fresh.decision_function(query), raw)
    np.testing.assert_array_equal(model.classes_, [-4, 11])
    np.testing.assert_array_equal(model.predict(query), np.where(raw > 0., 11, -4))
    prob = 1./(1.+np.exp(-raw))
    np.testing.assert_allclose(model.predict_proba(query), np.column_stack([1.-prob, prob]))
    assert model.n_features_in_ == 4 and len(model.estimators_) == 6
    assert model.dictionary_["groups"] == len(x)//3-2
    assert model.merge_error_ < 1.e-10
    _whole_groups(model.validation_fold_, 2)
    assert np.any(model.tables_.predict(query)*model.slopes_)
    np.testing.assert_array_equal(family["tree"].slopes_, 0.)
    assert family["single"].slopes_[1] == 0.
    for j, path in enumerate(model.estimators_):
        assert isinstance(path, WeavePath)
        assert path.n_estimators_ == max(h["paths"][j]["kept"] for h in model.calibration_)
        np.testing.assert_array_equal(path.rules_, family["tree"].estimators_[j].rules_)
        np.testing.assert_array_equal(path.values_, fresh.estimators_[j].values_)
        _whole_groups(path.encoder_.fold_, 5)
        # High-cardinality evidence, five indicators and a raw binary field.
        np.testing.assert_array_equal(path.parents_[:, 0], [0, 1, 2, 3, 0, 1, 1, 1, 1, 1])
        expanded = path.encoder_.transform(query)
        np.testing.assert_array_equal(expanded[0, [0, 4, 5, 6, 7, 8, 9]], 0.)
        np.testing.assert_array_equal(expanded[:, 2], query[:, 2])
    assert model.n_estimators_ == sum(m.n_estimators_ for m in model.estimators_)


@pytest.mark.parametrize("policy", ["strand", "tree", "single", "diagonal"])
def test_raw_field_shapley_after_compilation(panel, family, policy):
    x, _, _, query = panel
    model = family[policy]
    refs = np.vstack([x[[0, 31]], query[1]])
    expected, marginal = _permutation_shapley(model, query, refs, np.arange(x.shape[1]))
    base, phi = model.explain(query, reference=refs)
    np.testing.assert_allclose(base, expected, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(phi, marginal, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(base+phi.sum(1), model.decision_function(query), atol=1.e-11, rtol=0.)
    _, same = model.explain(query[:1], reference=query[0])
    np.testing.assert_allclose(same, 0., atol=1.e-12)


def test_contrast_depth_and_deferral_controls(panel, family):
    x, y, kw, _ = panel
    model = family["strand"]
    assert model.kappa == .45 and model.defer and WeavePath().kappa == 1.
    assert sum(m.max_depth == 8 for m in model.estimators_) == 2
    assert sum(m.levels_[..., 13].sum() for m in model.estimators_) > 0
    assert any(np.any((m.levels_[..., 10] > 0.) & (m.levels_[..., 9] < 1.))
               for m in model.estimators_ if m.max_depth == 8)
    for path in model.estimators_:
        assert path.kappa == (.45 if path.max_depth == 8 else 0.)
        if path.max_depth != 8:
            used = path.levels_[..., 0] > 0
            np.testing.assert_array_equal(path.levels_[..., 9][used], 1.)
    no_wait = clone(model).set_params(kappa=.7, defer=False).fit(x, y, **kw)
    for path in no_wait.estimators_:
        assert path.kappa == (.7 if path.max_depth == 8 else 0.)
        assert not path.defer
        np.testing.assert_array_equal(path.levels_[..., 12:], 0.)


def test_disabled_controls_recover_strandboost(panel):
    x, y, kw, query = panel
    previous = StrandBoost(**PARAMS).fit(x, y, **kw)
    control = WeaveBoost(**PARAMS, kappa=0., defer=False).fit(x, y, **kw)
    for a, b in zip(previous.estimators_, control.estimators_, strict=True):
        np.testing.assert_array_equal(a.rules_, b.rules_)
        np.testing.assert_allclose(a.values_, b.values_, rtol=0., atol=1.e-11)
    np.testing.assert_allclose(previous.decision_function(query), control.decision_function(query),
                               rtol=0., atol=1.e-11)


def test_relabeling_calibration_half_preserves_stopping_and_tables(panel, family):
    x, y, kw, query = panel
    v, labels = kw["eval_set"]
    model = family["strand"]
    stop = model.validation_fold_ == 0
    changed = np.where(stop, labels, 7-labels)
    other = clone(model).fit(x, y, **dict(kw, eval_set=(v, changed)))
    np.testing.assert_array_equal(other.validation_fold_, model.validation_fold_)
    np.testing.assert_array_equal(other.tables_.predict(query), model.tables_.predict(query))
    for key in ("paths", "rank", "mass", "center"):
        assert model.calibration_[0][key] == other.calibration_[0][key]
    assert model.calibration_[1]["paths"] != other.calibration_[1]["paths"]
    assert model.calibration_[0]["stop"] == other.calibration_[1]["calibrate"] == stop.sum()


def test_path_grouped_shapley_and_early_stopping(panel):
    x, y, kw, query = panel
    v, labels = kw["eval_set"]
    groups = [0, 1, 0, 2]
    model = WeavePath(**PARAMS).fit(x, y, groups=groups, eval_set=(v, 7-labels))
    assert model.n_estimators_ == 1+np.argmin(model.validation_curve_)
    assert model.evaluated_ == model.n_estimators_+model.patience < model.n_estimators
    short = clone(model).set_params(n_estimators=model.n_estimators_).fit(x, y, groups=groups)
    np.testing.assert_array_equal(model.energy_, short.energy_)
    np.testing.assert_array_equal(model.decision_function(query), short.decision_function(query))
    expected, marginal = _permutation_shapley(model, query, x[:1], groups)
    base, phi = model.explain(query, reference=x[0], groups=groups)
    np.testing.assert_allclose(base, expected, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(phi, marginal, atol=1.e-11, rtol=0.)
    with pytest.raises(ValueError):
        model.explain(query, reference=x[0], groups=np.arange(4))


def test_invalid_inputs(panel, family):
    x, y, kw, query = panel
    v, labels = kw["eval_set"]
    for params in (dict(kappa=True), dict(kappa=-.01), dict(kappa=np.nan), dict(kappa=np.inf),
                   dict(defer=1), dict(feature_fraction=0.), dict(min_leaf=0)):
        with pytest.raises(ValueError):
            WeavePath(n_estimators=1, **params).fit(x, y)
    for groups in ([0, 0, 2, 2], [0, 1], [1, 2, 3, 4]):
        with pytest.raises(ValueError):
            WeavePath(n_estimators=1).fit(x, y, groups=groups)
    for params in (dict(kappa=-.1), dict(defer=0), dict(policy="missing")):
        with pytest.raises(ValueError):
            WeaveBoost(n_estimators=1, **params).fit(x, y, **kw)
    for update in (dict(eval_set=None), dict(eval_set=(v, labels+1)), dict(cats=[1, 1]),
                   dict(cats=[4]), dict(entities=np.zeros(len(y), dtype=int)),
                   dict(validation_entities=np.arange(len(v)-1))):
        with pytest.raises(ValueError):
            WeaveBoost(n_estimators=1).fit(x, y, **dict(kw, **update))
    for bad in (query[:, :-1], query[:0], query*np.nan):
        with pytest.raises(ValueError):
            family["strand"].predict(bad)
        with pytest.raises(ValueError):
            family["strand"].explain(query, reference=bad)
