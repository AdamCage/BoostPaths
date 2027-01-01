"""Regression, jump accounting, and raw-field explanation checks for OffsetBoost."""

from itertools import permutations
import math

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.energy_paths import EnergyBoost
from boostpaths.offset_paths import OffsetBoost, OffsetBoostEnsemble
from boostpaths.offset_paths.encoding import FieldEncoder


GROUPS = np.array([0, 1, 1, 2, 3])
CATS = [0, 1, 3]


def _sample():
    rng = np.random.default_rng(256)
    cat = rng.integers(12, size=560)
    region = rng.integers(3, size=len(cat))
    flag = rng.integers(2, size=len(cat))
    x = np.column_stack((cat, region == 0, region == 1, rng.normal(size=len(cat)), flag))
    score = 2.8 * (cat % 2 - 0.5) + x[:, 3] + 0.7 * (region == 1) - 0.6 * flag
    y = (score + rng.normal(size=len(cat)) > 0).astype(int)
    return x, y


@pytest.mark.parametrize("evidence", [False, True])
def test_zero_offset_exactly_reproduces_255(evidence):
    x, y = _sample()
    opts = dict(n_estimators=13, max_depth=4, max_bins=19, strength=0.36,
                feature_fraction=0.70, random_state=256011)
    tr, va = x[:400], x[400:500]
    target = OffsetBoost(**opts, offset=0.0, evidence=evidence)
    target.fit(tr, y[:400], groups=GROUPS, cats=CATS, eval_set=(va, y[400:500]))
    assert clone(target).get_params() == target.get_params()
    src, valid, test, groups = tr, va, x[500:], GROUPS
    if evidence:
        enc = FieldEncoder()
        src = enc.fit_transform(tr, y[:400], GROUPS, CATS)
        valid, test, groups = enc.transform(va), enc.transform(test), enc.groups_
    control = EnergyBoost(**opts).fit(src, y[:400], groups=groups, eval_set=(valid, y[400:500]))
    for key in ("rules_", "values_", "levels_", "energy_", "validation_curve_"):
        np.testing.assert_array_equal(getattr(target, key), getattr(control, key))
    np.testing.assert_array_equal(target.decision_function(x[500:]), control.decision_function(test))


def test_retention_and_penalty_accounting_with_positive_initial_norm():
    x, y = _sample()
    model = OffsetBoost(n_estimators=12, max_depth=5, offset=1.6, feature_fraction=1.0)
    model.fit(x, y, groups=GROUPS, cats=CATS)
    np.testing.assert_array_equal(model.groups_, GROUPS)
    np.testing.assert_array_equal(model.encoder_.groups_, [*GROUPS, 0, 0])
    assert model.n_features_in_ == x.shape[1]
    assert model.tau_ == pytest.approx(model.strength * math.sqrt(2 * math.log(4)))
    h = model.offset * model.tau_
    energy = np.full(4, h**2)
    paid = 0.0
    lower = model.offset / (1 + model.offset)
    for row in model.levels_[model.levels_[:, :, 0] > 0]:
        _, col, _, raw, score, scale, previous, added = row
        field = model.encoder_.groups_[int(col)]
        assert previous == pytest.approx(energy[field])
        assert added == pytest.approx(scale**2 * raw)
        energy[field] += added
        assert scale == pytest.approx(1 / (1 + model.tau_ / math.sqrt(energy[field])))
        assert lower <= scale <= 1
        assert lower * raw <= score <= raw
        paid += (2 * scale - scale**2) * raw - score
    np.testing.assert_allclose(model.energy_, energy, atol=1e-12)
    assert paid == pytest.approx(2 * model.tau_ * (np.sqrt(energy) - h).sum(), abs=1e-10)


def test_early_stopping_discards_energy_beyond_validation_winner():
    x, y = _sample()
    model = OffsetBoost(n_estimators=20, patience=3, max_depth=4)
    model.fit(x[:400], y[:400], groups=GROUPS, cats=CATS, eval_set=(x[400:], 1-y[400:]))
    assert model.n_estimators_ == 1 and model.evaluated_ == 4
    first = clone(model).set_params(n_estimators=1).fit(x[:400], y[:400], groups=GROUPS, cats=CATS)
    for key in ("rules_", "values_", "energy_", "levels_"):
        np.testing.assert_array_equal(getattr(model, key), getattr(first, key))
    logits = model.decision_function(x[400:])
    loss = np.logaddexp(0.0, (2 * y[400:] - 1) * logits).mean()
    assert model.validation_curve_[0] == pytest.approx(loss)


def _raw_shapley(model, query, ref):
    # Each coalition is constructed before the encoder. Replacing a category
    # thus moves its identity, log odds and count together.
    paths = list(permutations(range(4)))
    game = {mask: model.decision_function(np.where(((mask >> GROUPS) & 1) == 1, query, ref))
            for mask in range(16)}
    phi = np.zeros((len(query), 4))
    for order in paths:
        mask = 0
        for field in order:
            nxt = mask | (1 << field)
            phi[:, field] += game[nxt] - game[mask]
            mask = nxt
    return game[0][0], phi / len(paths)


@pytest.mark.parametrize("ensemble", [False, True])
def test_explanations_on_raw_hybrids_and_unseen_category(ensemble):
    x, y = _sample()
    labels = np.where(y, "yes", "no")
    cls = OffsetBoostEnsemble if ensemble else OffsetBoost
    model = cls(n_estimators=9, feature_fraction=1.0)
    model.fit(x[:400], labels[:400], groups=GROUPS, cats=CATS, eval_set=(x[400:500], labels[400:500]))
    assert clone(model).get_params() == model.get_params()
    members = model.estimators_ if ensemble else [model]
    assert len(members) == (6 if ensemble else 1)
    assert all((m.rules_[:, :, 0] == x.shape[1]).any() for m in members)
    query = x[500:507].copy()
    query[0, 0] = 100
    ref = x[510:513] if ensemble else x[510]
    logits = model.decision_function(query)
    expected = np.mean([m.decision_function(query) for m in members], axis=0)
    np.testing.assert_allclose(logits, expected, atol=1e-12)
    np.testing.assert_allclose(model.predict_proba(query)[:, 1], 1 / (1 + np.exp(-logits)))
    np.testing.assert_array_equal(model.predict(query), np.where(logits > 0, "yes", "no"))
    base, phi = model.explain(query, reference=ref)
    exact = [_raw_shapley(model, query, r) for r in np.atleast_2d(ref)]
    np.testing.assert_allclose(base, np.mean([b for b, _ in exact]), atol=1e-12)
    np.testing.assert_allclose(phi, np.mean([p for _, p in exact], axis=0), atol=1e-12)
    np.testing.assert_allclose(base + phi.sum(axis=1), logits, atol=1e-12)
    if not ensemble:
        _, explicit = model.explain(query, reference=ref, groups=GROUPS)
        np.testing.assert_array_equal(explicit, phi)
        with pytest.raises(ValueError):
            model.explain(query, reference=ref, groups=np.arange(x.shape[1]))


@pytest.mark.parametrize("kw", [dict(offset=-1), dict(offset=np.inf), dict(offset=True),
                                dict(evidence="yes"), dict(strength=np.nan), dict(feature_fraction=0)])
def test_bad_parameters(kw):
    with pytest.raises(ValueError):
        OffsetBoost(n_estimators=1, **kw).fit(*_sample())


def test_bad_inputs():
    x, y = _sample()
    for opts in (dict(groups=GROUPS[:-1]), dict(cats=[9]), dict(eval_set=(x, y + 1))):
        with pytest.raises(ValueError):
            OffsetBoost(n_estimators=1).fit(x, y, **opts)
    with pytest.raises(ValueError):
        OffsetBoostEnsemble(n_estimators=1).fit(x, y, eval_set=None)
