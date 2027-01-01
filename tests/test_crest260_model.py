"""End-to-end synthetic checks of held-out calibration and compiled CrestBoost."""
from math import comb

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.crest_paths import CrestBoost
from boostpaths.loom_paths import LoomBoost


PARAMS = dict(n_estimators=8, patience=2, random_state=260021)
POLICIES = ("crest", "loss", "scale", "base")


def _sample(p):
    rng = np.random.default_rng(260013+p)
    a = rng.integers(18, size=192)
    b = rng.integers(2, size=len(a))
    c = rng.normal(size=(len(a), p-2))
    x = np.column_stack((a, b, 1-b, c))
    groups = np.r_[0, 1, 1, np.arange(2, p)]
    score = 1.6*(a % 3 == 0) + 1.8*b - 1.5 + .75*c.sum(1)
    y = np.where(score + rng.normal(size=len(a)) > 0, 7, -3)
    v, labels = x[128:184].copy(), y[128:184].copy()
    entities = np.arange(len(v))*11
    # Equal entity, equal row, equal entity, equal row. Link transitively.
    entities[[1, 3]] = entities[[0, 2]]
    v[[2, 4]] = v[[1, 3]]
    query = x[184:].copy()
    query[0, 0] = 1000  # unseen categorical level
    return x[:128], y[:128], dict(groups=groups, cats=[0, 1], eval_set=(v, labels),
                                  validation_entities=entities), query


@pytest.fixture(scope="module")
def family():
    x, y, kw, query = _sample(4)
    models = CrestBoost(**PARAMS).fit_family(x, y, **kw)
    assert set(models) == set(POLICIES)
    return x, y, kw, query, models


@pytest.mark.parametrize("policy", POLICIES)
def test_family_matches_independent_fit_and_classifier_api(family, policy):
    x, y, kw, query, models = family
    model = models[policy]
    fresh = clone(model)
    assert fresh.get_params() == model.get_params() and fresh.policy == policy
    with pytest.raises(NotFittedError):
        fresh.decision_function(query)
    assert fresh.fit(x, y, **kw) is fresh
    raw = model.decision_function(query)
    np.testing.assert_allclose(fresh.decision_function(query), raw, atol=1.e-12, rtol=0.)
    np.testing.assert_array_equal(model.classes_, [-3, 7])
    np.testing.assert_array_equal(model.predict(query), np.where(raw > 0, 7, -3))
    np.testing.assert_allclose(model.predict_proba(query), np.column_stack((expit(-raw), expit(raw))))
    assert model.n_features_in_ == x.shape[1]
    np.testing.assert_array_equal(model.groups_, kw["groups"])
    assert model.merge_error_ < 1.e-10 and len(model.calibration_) == 2
    assert len(model.estimators_) == 6
    kept = [max(h["paths"][j]["kept"] for h in model.calibration_) for j in range(6)]
    assert model.n_estimators_ == sum(kept)
    for j, fitted in enumerate(model.estimators_):
        assert len(fitted.rules_) == len(fitted.values_) == fitted.n_estimators_ == kept[j]
        np.testing.assert_array_equal(fitted.rules_, models["base"].estimators_[j].rules_)
        np.testing.assert_allclose(fitted.values_, fresh.estimators_[j].values_, atol=1.e-12, rtol=0.)


def _stopped(model, query, kept, rank, budget):
    """Traverse each original tree and stop before its first unaffordable split."""
    data = model.encoder_.transform(query)
    out = np.full(len(data), model.intercept_)
    for i, row in enumerate(data):
        for rules, values in zip(model.rules_[:kept], model.values_[:kept], strict=True):
            node, seen = 0, set()
            while node < len(rules) and rules[node, 0] >= 0:
                col, cut = rules[node, :2]
                field = model.parents_[col, 0]
                seen.add(field)
                if rank[field] > budget[0] or len(seen) > budget[1]:
                    break
                right = row[col] > model.thresholds_[col][cut]
                node = 2*node + 1 + int(right)
            out[i] += values[node]
    return out


def test_disjoint_halves_and_direct_oracle_for_unequal_prefixes(family):
    x, y, kw, query, models = family
    first = models["crest"]
    v, labels = kw["eval_set"]
    ids = first.validation_fold_
    assert set(ids) == {0, 1} and len(set(ids[:5])) == 1
    flip = np.where(ids == 1, 4-labels, labels)
    fresh = clone(first).fit(x, y, **dict(kw, eval_set=(v, flip)))
    np.testing.assert_array_equal(ids, fresh.validation_fold_)
    a, b = first.calibration_
    aa, bb = fresh.calibration_
    assert a["stop"] == b["calibrate"] == (ids == 0).sum()
    assert b["stop"] == a["calibrate"] == (ids == 1).sum()
    # Only half 0's calibration responses were changed. Its stopping
    # histories and all predictors used to build its basis must agree.
    for name in ("paths", "rank", "mass", "center", "budgets"):
        assert a[name] == aa[name]
    assert a["solutions"]["crest"]["b"] != aa["solutions"]["crest"]["b"]
    assert b["paths"] != bb["paths"]
    assert any(u["kept"] != w["kept"] for u, w in zip(aa["paths"], bb["paths"], strict=True))

    for j, ((depth, eta, reg), compiled) in enumerate(zip(fresh.settings, fresh.estimators_, strict=True)):
        # Grow an independent full trajectory without the validation set.
        original = LoomBoost(max_depth=depth, learning_rate=eta, l2=reg, max_pairs=0,
                             **dict(PARAMS, random_state=first.random_state+j))
        original.fit(x, y, groups=kw["groups"], cats=kw["cats"])
        np.testing.assert_array_equal(compiled.rules_, original.rules_[:compiled.n_estimators_])
        expected = np.zeros(len(query))
        for part in (aa, bb):
            kept = part["paths"][j]["kept"]
            sol = part["solutions"]["crest"]
            columns = np.column_stack([_stopped(original, query, kept, part["rank"], limits)
                                       for limits in part["budgets"]])
            expected += .5*(sol["shift"]+columns @ sol["weights"])
        np.testing.assert_allclose(compiled.decision_function(query), expected, atol=1.e-11, rtol=0.)


@pytest.mark.parametrize("p", [2, 3, 4, 5])
def test_original_field_shapley_by_all_raw_substitutions(p):
    x, y, kw, query = _sample(p)
    model = CrestBoost(**PARAMS).fit(x, y, **kw)
    refs = x[[0, 3, 8]]
    masks = np.arange(1 << p)
    # All columns of a raw indicator group switch together, before encoding.
    use = ((masks[:, None] >> kw["groups"]) & 1).astype(bool)
    all_rows = np.where(use[:, None, None], query[None, None], refs[None, :, None])
    games = model.decision_function(all_rows.reshape(-1, x.shape[1]))
    game = games.reshape(len(masks), len(refs), len(query)).mean(1)
    expected = np.zeros((len(query), p))
    for j in range(p):
        for mask in range(1 << p):
            if not (mask & (1 << j)):
                delta = game[mask | (1 << j)] - game[mask]
                expected[:, j] += delta/(p*comb(p-1, mask.bit_count()))
    base, phi = model.explain(query, reference=refs)
    np.testing.assert_allclose(base, game[0], atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(phi, expected, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(base+phi.sum(1), game[-1], atol=1.e-11, rtol=0.)
    _, same = model.explain(query[:1], reference=query[0])
    np.testing.assert_allclose(same, 0., atol=1.e-12, rtol=0.)


def test_invalid_fits_and_queries(family):
    x, y, kw, query, models = family
    v, labels = kw["eval_set"]
    model = CrestBoost(n_estimators=1)
    for update in (dict(policies=()), dict(policies=("lost",)), dict(policies=("base", "base")),
                   dict(eval_set=None), dict(eval_set=(v[:, :-1], labels)),
                   dict(eval_set=(v, labels+1)), dict(eval_set=(v*np.nan, labels)),
                   dict(validation_entities=np.zeros(len(v), dtype=int)),
                   dict(validation_entities=np.arange(len(v)-1)), dict(groups=np.ones(x.shape[1], int)),
                   dict(cats=[0, 0])):
        with pytest.raises(ValueError):
            model.fit_family(x, y, **dict(kw, **update))
    for k, bad in (("random_state", True), ("random_state", -1), ("policy", "bad"),
                   ("feature_fraction", 0), ("n_estimators", 0)):
        with pytest.raises(ValueError):
            clone(model).set_params(**{k: bad}).fit(x, y, **kw)
    with pytest.raises(ValueError):
        model.fit(x, np.ones(len(x)), **kw)
    with pytest.raises(ValueError, match="nine"):
        model.fit(x[:8], np.tile([-3, 7], 4), **kw)
    with pytest.raises(ValueError, match="two fields"):
        model.fit(x[:, :1], y, eval_set=(v[:, :1], labels))
    fitted = models["crest"]
    for ref in ([], np.empty((0, x.shape[1])), query[:, :-1], query[0]*np.nan):
        with pytest.raises(ValueError):
            fitted.explain(query, reference=ref)
    with pytest.raises(ValueError):
        fitted.predict(query[:, :-1])
