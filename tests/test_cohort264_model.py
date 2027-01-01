"""Function, ablation, attribution and role-separation checks for CohortBoost."""
from itertools import permutations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.cohort_paths import CohortBoost, CohortPath
from boostpaths.cohort_paths.calibration import unit_weights
from boostpaths.weave_paths import WeaveBoost

CFG = dict(n_estimators=7, patience=3, random_state=264011)


def sample():
    rng = np.random.default_rng(42)
    ids = np.repeat(np.arange(90), np.tile([1, 3, 5], 30))
    x = rng.normal(size=(len(ids), 4))
    x[:, 0] = rng.integers(0, 5, size=len(ids))
    x[:, 1] = rng.integers(0, 30, size=len(ids))
    y = np.where(x[:, 2]+(x[:, 0] > 3)+rng.normal(size=90)[ids] > .3, 7, -2)
    a, b = ids < 60, (ids >= 60) & (ids < 84)
    k = dict(cats=[0, 1], eval_set=(x[b], y[b]), units=ids[a], validation_units=ids[b],
             entities=ids[a]//2, validation_entities=ids[b]//2)
    return x[a], y[a], k, x[ids >= 84][:6]


def test_clone_and_refit():
    x, y, kw, query = sample()
    base = CohortBoost(**CFG)
    model = clone(base)
    assert model.get_params() == base.get_params()
    with pytest.raises(NotFittedError):
        model.predict_proba(query)
    family = model.fit_family(x, y, **kw, policies=("strand", "tree"))
    for name in family:
        m = family[name]
        refit = clone(base).set_params(policy=name).fit(x, y, **kw)
        np.testing.assert_array_equal(m.decision_function(query), refit.decision_function(query))
        np.testing.assert_array_equal(m.classes_, [-2, 7])
        np.testing.assert_allclose(m.predict_proba(query).sum(1), 1.)
        assert m.merge_error_ < 1.e-10
        assert all(len(set(m.validation_fold_[kw["validation_entities"] == key])) == 1
                   for key in np.unique(kw["validation_entities"]))
    for a, b in zip(family["strand"].estimators_, family["tree"].estimators_, strict=True):
        np.testing.assert_array_equal(a.rules_, b.rules_)
        np.testing.assert_array_equal(a.levels_, b.levels_)
    assert sum(a.levels_[..., 16].sum() for a in family["strand"].estimators_) > 0


@pytest.mark.parametrize("adjustment", ["local", "global", "none"])
def test_exact_game_with_unknown_categories(adjustment):
    x, y, kw, q = sample()
    q[0, :2] = [-10, -20]
    refs = x[:3]
    m = CohortBoost(**CFG, adjustment=adjustment).fit(x, y, **kw)
    base, phi = m.explain(q, reference=refs)
    np.testing.assert_allclose(base+phi.sum(1), m.decision_function(q), atol=1.e-11, rtol=0.)
    orders = np.array(list(permutations(range(4))))
    mask = np.argsort(orders, axis=1)[:, None, :] < np.arange(5)[None, :, None]
    hybrids = np.where(mask[:, :, None, None], q[None, None, :, None, :], refs[None, None, None])
    values = m.decision_function(hybrids.reshape(-1, 4)).reshape(24, 5, len(q), len(refs)).mean(3)
    direct = np.zeros_like(phi)
    for order, deltas in zip(orders, np.diff(values, axis=1), strict=True):
        direct[:, order] += deltas.T/24
    np.testing.assert_allclose(base, values[:, 0], atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(phi, direct, atol=1.e-11, rtol=0.)


@pytest.mark.parametrize("adjustment", ["local", "global", "none"])
def test_singleton_limit(adjustment):
    x, y, kw, q = sample()
    for k in ("units", "validation_units"):
        kw.pop(k)
    a = CohortBoost(**CFG, adjustment=adjustment).fit(x, y, **kw)
    b = WeaveBoost(**CFG).fit(x, y, **kw)
    np.testing.assert_array_equal(a.decision_function(q), b.decision_function(q))
    assert a.calibration_ == b.calibration_
    for one, two in zip(a.estimators_, b.estimators_, strict=True):
        np.testing.assert_array_equal(one.rules_, two.rules_)
        np.testing.assert_array_equal(one.levels_[..., :14], two.levels_)


def test_weighted_stopping_curve():
    x, y, kw, _ = sample()
    v, z = kw["eval_set"]
    ids, units = kw["units"], kw["validation_units"]
    a = CohortPath(**CFG).fit(x, y, units=ids, eval_set=(v, z), validation_units=units)
    prob = np.average(y == 7, weights=unit_weights(ids))
    np.testing.assert_allclose(a.intercept_, np.log(prob/(1.-prob)))
    loss = np.logaddexp(0., np.where(z == 7, -1., 1.)*a.decision_function(v))
    np.testing.assert_allclose(np.average(loss, weights=unit_weights(units)), min(a.validation_curve_))
    assert a.n_estimators_ == np.argmin(a.validation_curve_)+1


@pytest.mark.parametrize("problem", ["lost", "short", "overlap", "nested", "float", "mode", "balance"])
def test_invalid_roles_and_options(problem):
    x, y, kw, _ = sample()
    args = {}
    if problem == "lost":
        kw.pop("units")
    elif problem == "short":
        kw["units"] = kw["units"][:-1]
    elif problem == "overlap":
        kw["validation_units"] = kw["validation_units"]-60
    elif problem == "nested":
        kw["entities"] = np.arange(len(y))
    elif problem == "float":
        kw["units"] = kw["units"].astype(float)
    elif problem == "mode":
        args["adjustment"] = "auto"
    else:
        args["balance"] = 1
    with pytest.raises(ValueError):
        CohortBoost(**args, **CFG).fit(x, y, **kw)
