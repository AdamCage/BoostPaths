"""Synthetic end-to-end checks for the grouped dictionary, tree paths and calibration."""
from math import comb

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.loom_paths import LoomBoost
from boostpaths.strand_paths import StrandBoost
from boostpaths.strand_paths.trees import EntityMap, calibrate


PARAMS = dict(n_estimators=7, patience=2, random_state=261071, min_leaf=3)
POLICIES = ("strand", "tree", "single", "diagonal")


def _sample():
    rng = np.random.default_rng(261007)
    n = 680
    block = rng.choice(8, n, p=np.arange(1, 9)/36)
    a, b, c = rng.integers(2, size=(3, n))
    noise = rng.normal(size=n)
    x = np.column_stack((2*block+a, 2*block+b, 2*block+c, noise))
    z = 2.4*(2.*(a ^ b ^ c)-1) + 1.4*noise + .9*(2*a-1) + .4*(block-4.5)
    y = np.where(z+rng.normal(size=n) > 0, 3, -7)
    entities = (np.arange(n)//2)*33+82
    # In each role equal profiles link the first three pairs transitively.
    x[[2, 4, 482, 484]] = x[[1, 3, 481, 483]]
    query = x[672:].copy()
    query[0, 0], query[1, 2] = 100., -2.
    query[2, :3] = [3., 12., 1.]  # known levels, unseen triple
    return x[:480], y[:480], dict(cats=[0, 1, 2], eval_set=(x[480:672], y[480:672]),
                                  entities=entities[:480], validation_entities=entities[480:672]), query


@pytest.fixture(scope="module")
def family():
    x, y, kw, query = _sample()
    models = StrandBoost(**PARAMS).fit_family(x, y, **kw)
    assert set(models) == set(POLICIES)
    assert any(len(k.fields) == 3 for k, _ in models["strand"].tables_.terms)
    assert models["strand"].slopes_[1] > 0
    assert models["diagonal"].slopes_[2] > 0
    return x, y, kw, query, models


@pytest.mark.parametrize("policy", POLICIES)
def test_family_clone_individual_fit_and_classifier_api(family, policy):
    x, y, kw, query, models = family
    model = models[policy]
    fresh = clone(model)
    assert fresh.get_params() == dict(model.get_params(), policy=policy)
    with pytest.raises(NotFittedError):
        fresh.decision_function(query)
    with pytest.raises(NotFittedError):
        fresh.explain(query, reference=query[0])
    assert fresh.fit(x, y, **kw) is fresh
    raw = model.decision_function(query)
    np.testing.assert_allclose(fresh.decision_function(query), raw, atol=1.e-12, rtol=0.)
    np.testing.assert_array_equal(raw, [model.decision_function(r[None])[0] for r in query])
    np.testing.assert_array_equal(model.classes_, [-7, 3])
    np.testing.assert_array_equal(model.predict(query), np.where(raw > 0, 3, -7))
    np.testing.assert_allclose(model.predict_proba(query), np.column_stack((expit(-raw), expit(raw))))
    assert model.n_features_in_ == x.shape[1] and model.merge_error_ < 1.e-10
    assert len(model.estimators_) == 6 and len(model.calibration_) == 2
    assert model.dictionary_["groups"] == len(x)//2-2
    lengths = [max(h["paths"][j]["kept"] for h in model.calibration_) for j in range(6)]
    assert model.n_estimators_ == sum(lengths)
    for j, path in enumerate(model.estimators_):
        assert path.n_estimators_ == len(path.rules_) == len(path.values_) == lengths[j]
        np.testing.assert_array_equal(path.rules_, models["tree"].estimators_[j].rules_)
        np.testing.assert_allclose(path.values_, fresh.estimators_[j].values_, atol=1.e-12, rtol=0.)
        _assert_whole_entities(path.encoder_.fold_, 5)
    np.testing.assert_allclose(model.slopes_, np.mean(
        [h["fits"][policy]["blocks"] for h in model.calibration_], axis=0))
    if policy == "tree":
        np.testing.assert_array_equal(model.slopes_, 0.)
    elif policy == "single":
        assert model.slopes_[1] == 0.


def _assert_whole_entities(folds, k):
    # The first six rows form one connected component. Each following pair
    # is an entity. Check balanced counts of components, including all rows.
    assert np.all(folds[:6] == folds[0])
    np.testing.assert_array_equal(folds[6::2], folds[7::2])
    counts = np.bincount(np.r_[folds[0], folds[6::2]], minlength=k)
    assert len(counts) == k and np.ptp(counts) <= 1


def _check_coalitions(model, query, refs):
    p = query.shape[1]
    masks = np.arange(2**p)
    take = ((masks[:, None] >> np.arange(p)) & 1).astype(bool)
    hybrids = np.where(take[:, None, None], query[None, None], refs[None, :, None])
    values = model.decision_function(hybrids.reshape(-1, p))
    game = values.reshape(len(masks), len(refs), len(query)).mean(1)
    expected = np.zeros_like(query)
    for j in range(p):
        for mask in range(2**p):
            if not mask & (1 << j):
                delta = game[mask | (1 << j)] - game[mask]
                expected[:, j] += delta/(p*comb(p-1, mask.bit_count()))
    base, phi = model.explain(query, reference=refs)
    np.testing.assert_allclose(base, game[0], atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(phi, expected, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(base+phi.sum(1), game[-1], atol=1.e-11, rtol=0.)
    _, same = model.explain(query[:1], reference=query[0])
    np.testing.assert_allclose(same, 0., atol=1.e-12, rtol=0.)


def test_full_model_shapley_for_known_and_novel_references(family):
    x, _, _, query, models = family
    for model in models.values():
        _check_coalitions(model, query, np.vstack([x[0], x[17], query[1]]))


def test_entity_exclusion_probe_and_independent_log_odds():
    g = np.repeat(np.arange(25), 4)
    i = np.arange(len(g))
    x = np.column_stack(((i//2) % 17, i % 4, i % 2, i))
    y = (i % 7 < 2).astype(float)
    enc = EntityMap()
    a = enc.fit_transform(x, y, (0, 1, 2), g, 261)
    np.testing.assert_allclose(a, EntityMap().fit_transform(x.astype(float), y, (0, 1, 2), g, 261))
    np.testing.assert_array_equal(enc.parents_[:, 0], [0, 1, 2, 3, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(enc.parents_[:, 0], enc.parents_[:, 1])
    np.testing.assert_array_equal(a[:, 5:], np.eye(4)[x[:, 1]])
    np.testing.assert_array_equal(a[:, 1:4], x[:, 1:4])
    deployed = enc.transform(x)
    for j, level in enumerate(x[:, 0]):
        same = x[:, 0] == level
        support = len(set(g[same]))
        assert a[j, 0] == pytest.approx(np.log(support))
        assert deployed[j, 0] == pytest.approx(np.log1p(support))
        for design, use in ((a, enc.fold_ != enc.fold_[j]), (deployed, np.ones(len(x), bool))):
            p = (y[use].sum()+.5)/(use.sum()+1)
            sample = y[use & same]
            odds = (sample.sum()+10*p)/((1.-sample).sum()+10*(1.-p))
            assert design[j, 4] == pytest.approx(np.log(odds*(1.-p)/p), abs=1.e-12)
    for group in range(25):
        assert len(set(enc.fold_[g == group])) == 1
    for half in range(5):
        hold = enc.fold_ == half
        changed = EntityMap()
        other = changed.fit_transform(x, np.where(hold, 1.-y, y), (0, 1, 2), g, 261)
        np.testing.assert_array_equal(enc.fold_, changed.fold_)
        np.testing.assert_array_equal(a[hold], other[hold])
        assert np.any(a[~hold, 4] != other[~hold, 4])
    novel = enc.transform(np.array([[-8., 99., 1., 12.]]))
    np.testing.assert_array_equal(novel, [[0., 99., 1., 12., 0., 0., 0., 0., 0.]])
    # Exercise the same encoder after binding it to a deployed tree predictor.
    clf = StrandBoost(**PARAMS).fit(x[:80], y[:80], cats=(0, 1, 2), entities=g[:80],
                                   eval_set=(x[80:], y[80:]), validation_entities=g[80:])
    query = np.vstack([[-8., 99., 1., 12.], x[92:96]])
    _check_coalitions(clf, query, x[[0, 1, 7]].astype(float))


@pytest.mark.parametrize("side", [0, 1])
def test_complementary_validation_and_unchanged_stopping_histories(family, side):
    x, y, kw, query, models = family
    model = models["strand"]
    v, labels = kw["eval_set"]
    ids = model.validation_fold_
    _assert_whole_entities(ids, 2)
    stop = ids == side
    changed = np.where(stop, labels, -4-labels)
    fresh = clone(model).fit(x, y, **dict(kw, eval_set=(v, changed)))
    np.testing.assert_array_equal(ids, fresh.validation_fold_)
    assert fresh.dictionary_["fits"]["strand"] == model.dictionary_["fits"]["strand"]
    np.testing.assert_array_equal(model.tables_.predict(query), fresh.tables_.predict(query))
    a, b = model.calibration_[side], fresh.calibration_[side]
    reverse = fresh.calibration_[1-side]
    assert a["stop"] == reverse["calibrate"] == stop.sum()
    assert a["calibrate"] == reverse["stop"] == (~stop).sum()
    for key in ("paths", "rank", "mass", "center", "budgets"):
        assert a[key] == b[key]
    assert a["fits"]["strand"]["b"] != b["fits"]["strand"]["b"]
    assert model.calibration_[1-side]["paths"] != reverse["paths"]
    assert any(u["kept"] != w["kept"] for u, w in zip(b["paths"], reverse["paths"], strict=True))
    _check_coalitions(fresh, query, x[:2])
    if side == 0:
        _check_separate_prefixes(fresh, x, y, query)


def _check_separate_prefixes(model, x, y, query):
    """Rebuild the trees without validation and walk each budget from the root."""
    # All categoricals in this fixture have 16 levels and use one-hot columns.
    def expand(rows):
        indicators = [rows[:, j, None] == np.unique(x[:, j]) for j in range(3)]
        return np.column_stack([rows, *indicators])

    fields = np.r_[np.arange(4), np.repeat(np.arange(3), 16)]
    expected = np.zeros(len(query))
    for j, (depth, eta, reg) in enumerate(model.settings):
        original = LoomBoost(max_depth=depth, learning_rate=eta, l2=reg, max_pairs=0,
                             **dict(PARAMS, random_state=model.random_state+j))
        original.fit(expand(x), y, groups=fields)
        fitted = model.estimators_[j]
        np.testing.assert_array_equal(fitted.rules_, original.rules_[:fitted.n_estimators_])
        for half in model.calibration_:
            kept = half["paths"][j]["kept"]
            fit = half["fits"][model.policy]
            for i, row in enumerate(expand(query)):
                raw = fit["shift"]
                for (rank, order), w in zip(half["budgets"], fit["weights"], strict=True):
                    score = original.intercept_
                    for t in range(kept):
                        node, seen = 0, set()
                        rules = original.rules_[t]
                        while node < len(rules) and rules[node, 0] >= 0:
                            col, cut = rules[node, :2]
                            field = fields[col]
                            seen.add(field)
                            if half["rank"][field] > rank or len(seen) > order:
                                break
                            right = row[col] > original.thresholds_[col][cut]
                            node = node*2+1+int(right)
                        score += original.values_[t, node]
                    raw += w*score
                expected[i] += raw/12.
    tables = model.tables_.predict(query)
    for half in model.calibration_:
        expected += .5*(tables @ half["fits"][model.policy]["blocks"])
    np.testing.assert_allclose(model.decision_function(query), expected, atol=1.e-11, rtol=0.)


@pytest.mark.parametrize("off", [(), (0,), (0, 1, 2)])
def test_calibration_direct_objective_and_projected_gradient(off):
    rng = np.random.default_rng(261013)
    g = np.repeat(np.arange(20), 1+np.arange(20) % 4)
    z = rng.normal(size=(len(g), 4))
    a = rng.normal(size=(len(g), 3))
    y = (a[:, 1]+a[:, 0]+z[:, 0]-z[:, 2] > 0).astype(float)
    a[:, list(off)] = 0.
    mu = .25
    b, w, alpha, stats = calibrate(z, a, y, mu, g)
    assert np.all(w >= 0.) and np.all(alpha >= 0.)
    np.testing.assert_array_equal(alpha[list(off)], 0.)
    size = len(g)**2/sum(np.bincount(g)**2)
    assert stats["effective"] == pytest.approx(size)
    f = mu+b+z @ w+a @ alpha
    swap, total = w[-1]+alpha[0]-1., w.sum()+alpha[0]-1.
    penalty = (32*b*b + 10*np.sum(w[:-1]**2) + 2*np.sum(alpha**2)
               + 32*swap**2 + 16*total**2)
    value = size*np.logaddexp(0., (1.-2*y)*f).mean()+penalty
    assert stats["value"] == pytest.approx(value, abs=1.e-11)
    r = (expit(f)-y)*size/len(g)
    grad_w = z.T @ r + np.r_[20*w[:-1], 64*swap] + 32*total
    grad_a = a.T @ r + 4*alpha
    grad_a[0] += 64*swap+32*total
    grad_a[list(off)] = 0.
    projected = np.r_[r.sum()+64*b, np.minimum(w, grad_w), np.minimum(alpha, grad_a)]
    np.testing.assert_allclose(projected, 0., atol=5.e-6, rtol=0.)


def test_invalid_training_roles_and_prediction_shapes(family):
    x, y, kw, query, models = family
    v, z = kw["eval_set"]
    model = StrandBoost(n_estimators=1)
    for update in (dict(policies=()), dict(policies=("tree", "tree")), dict(policies=("bad",)),
                   dict(eval_set=None), dict(eval_set=(v,)), dict(eval_set=(v, z+1)),
                   dict(eval_set=(v[:, :-1], z)), dict(eval_set=(v*np.nan, z)),
                   dict(entities=np.arange(len(x)) % 2), dict(entities=np.arange(len(x)-1)),
                   dict(validation_entities=np.zeros(len(v), dtype=int)),
                   dict(validation_entities=np.arange(len(v), dtype=float)),
                   dict(cats=[0, 0]), dict(cats=[x.shape[1]])):
        with pytest.raises(ValueError):
            model.fit_family(x, y, **dict(kw, **update))
    for key, value in (("policy", "bad"), ("random_state", True), ("random_state", -1),
                       ("feature_fraction", 0.), ("min_leaf", 0)):
        with pytest.raises(ValueError):
            clone(model).set_params(**{key: value}).fit(x, y, **kw)
    with pytest.raises(ValueError):
        model.fit(x, np.zeros(len(x)), **kw)
    fitted = models["strand"]
    for bad in (query[:, :-1], np.empty((0, x.shape[1])), query*np.nan):
        with pytest.raises(ValueError):
            fitted.predict(bad)
        with pytest.raises(ValueError):
            fitted.explain(query, reference=bad)
