"""Fit-level tests for overlapping fields and exact games before encoding."""
from math import comb, sqrt

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.loom_paths import LoomBoost, LoomBoostEnsemble
from boostpaths.loom_paths.kernel import overlap, select
from boostpaths.offset_paths import OffsetBoost
from research.loom257.proof import step

GROUPS = np.array([0, 1, 2, 2, 3])
CATS = [0, 1]


def _data(seed=257):
    rng = np.random.default_rng(seed)
    cells = np.indices((8, 8)).reshape(2, -1).T
    # A single common cell, rare off-diagonals and a continuous profile ID.
    counts = np.full((8, 8), 5)
    counts[:2, :2] = 1
    counts[0, 0] = 100
    a, b = np.repeat(cells, counts.ravel(), axis=0).T
    region = rng.integers(3, size=len(a))
    z = rng.normal(size=len(a))
    x = np.column_stack((a, b, region == 0, region == 1, z))
    main = (a == 0) & (b == 0)
    y = (3.5*main + .9*(a < 4) + .4*(region == 1) + .55*z + rng.normal(size=len(a)) > 1.65)
    return x, y.astype(int), main.astype(int)


def test_overlap_profiles_and_sampling_require_both_fields():
    rng = np.random.default_rng(257012)
    for _ in range(250):
        a, u, v, tau = 10.**rng.uniform(-2., 1., size=4)
        r, expected, _ = step(a, [u, v], [.5, .5], tau)
        for e, f in ((u*u, v*v), (v*v, u*u)):
            score, scale = overlap(a*a, e, f, tau)
            assert score == pytest.approx(expected, abs=1e-11, rel=1e-11)
            assert scale*a == pytest.approx(r, abs=1e-11, rel=1e-11)
    assert overlap(4., 1., 2., 0.) == (4., 1.)
    scores = np.array([[10., 50.], [1., 0.], [0., 2.]])
    parents = np.array([[0, 1], [0, 0], [1, 1]])
    detached = np.array([[2, 2], [0, 0], [1, 1]])
    for charges in (parents, detached):
        for mask, col in (([True, True], 0), ([True, False], 1), ([False, True], 2)):
            result = select(scores, parents, charges, np.ones(3), .5, np.array(mask))
            assert result[0] == col


@pytest.mark.parametrize("targets", [False, True])
@pytest.mark.parametrize("coupled", [False, True])
def test_trace_replays_sequential_penalty_and_energy(targets, coupled):
    x, y, _ = _data()
    model = LoomBoost(n_estimators=10, max_depth=5, feature_fraction=1.,
                      pair_targets=targets, coupled=coupled)
    model.fit(x, y, groups=GROUPS, cats=CATS)
    h = 2*model.tau_
    accounts = 4 if coupled else 5
    charges = model.parents_.copy()
    if not coupled:
        charges[model.encoder_.offset_:] = 4
    np.testing.assert_array_equal(model.charges_, charges)
    roots, paid = [h]*accounts, 0.
    unequal_pair = False
    for tree, levels in zip(model.rules_, model.levels_, strict=True):
        for depth, trace in enumerate(levels):
            used, col, cut, gain, score, scale, ea, added, eb = trace
            layer = tree[2**depth-1:2**(depth+1)-1]
            active = layer[layer[:, 0] >= 0]
            assert len(active) == used
            if not used:
                np.testing.assert_array_equal(trace, 0.)
                continue
            assert np.all(active == [col, cut, col, cut, 12])
            i, j = charges[int(col)]
            assert ea == pytest.approx(roots[i]**2)
            assert eb == pytest.approx(roots[j]**2)
            unequal_pair |= i != j and abs(ea-eb) > 1e-5
            weights = np.bincount([i, j], minlength=accounts)/2
            r, value, roots = step(sqrt(gain), roots, weights, model.tau_)
            assert score == pytest.approx(value, abs=1e-10, rel=1e-11)
            assert scale*sqrt(gain) == pytest.approx(r, abs=1e-11)
            assert added == pytest.approx(r*r, abs=1e-10, rel=1e-10)
            paid += (2*scale-scale**2)*gain-score
    assert bool(unequal_pair) == coupled
    if not coupled:
        assert roots[4] > h
    assert paid == pytest.approx(2*model.tau_*(sum(roots)-accounts*h), abs=1e-10)
    np.testing.assert_allclose(model.energy_, np.square(roots), rtol=1e-11, atol=1e-10)


def _raw_game(model, query, ref):
    # Rebuild all 16 raw hybrids before applying any fitted category tables.
    scores = [model.decision_function(np.where((mask >> GROUPS) & 1, query, ref))
              for mask in range(16)]
    phi = np.zeros((len(query), 4))
    for field in range(4):
        bit = 1 << field
        for mask in range(16):
            if not mask & bit:
                phi[:, field] += (scores[mask | bit]-scores[mask])/(4*comb(3, mask.bit_count()))
    return scores[0][0], phi


def test_learned_stump_with_only_one_positive_mixed_cell():
    x, _, y = _data()
    model = LoomBoost(n_estimators=1, max_depth=1, feature_fraction=1.)
    model.fit(x, y, groups=GROUPS, cats=CATS)
    np.testing.assert_array_equal(model.parents_[model.rules_[0, 0, 0]], [0, 1])
    ref = np.array([1., 0., 1., 0., 0.])
    query = np.array([[0., 1., 1., 0., 0.]])
    # Equal endpoints hide opposite nonzero contributions from the mixed rows.
    base, phi = model.explain(query, reference=ref)
    assert base == pytest.approx(model.decision_function(query)[0])
    assert phi[0, 0] > .01 and phi[0, 1] == pytest.approx(-phi[0, 0])
    np.testing.assert_allclose(phi, _raw_game(model, query, ref)[1], atol=1e-12)


@pytest.mark.parametrize("cls", [LoomBoost, LoomBoostEnsemble])
@pytest.mark.parametrize("coupled", [False, True])
def test_grouped_shapley_and_seed_schedule(cls, coupled):
    x, y, _ = _data()
    valid, labels, _ = _data(258)
    model = cls(n_estimators=5, random_state=96, feature_fraction=1., pair_targets=True,
                coupled=coupled)
    model.fit(x, np.where(y, "yes", "no"), eval_set=(valid, np.where(labels, "yes", "no")),
              groups=GROUPS, cats=CATS)
    unfitted = clone(model)
    assert unfitted.get_params() == model.get_params()
    with pytest.raises(NotFittedError):
        unfitted.decision_function(valid)
    ensemble = cls is LoomBoostEnsemble
    members = model.estimators_ if ensemble else [model]
    count = 6 if ensemble else 1
    assert [m.random_state for m in members] == list(range(96, 96+count))
    assert all(m.coupled == coupled for m in members)
    assert len({m.encoder_.fold_ids_.tobytes() for m in members}) == count
    assert all(m.rules_[0, 0, 0] >= m.encoder_.offset_ for m in members)
    assert model.n_estimators_ == sum(m.n_estimators_ for m in members)
    query = valid[[0, 100, 145, 210, 250, -1]].copy()
    query[0, 0], query[1, 1] = -1., 90.
    ref = valid[[5, 120, -5]] if ensemble else valid[123]
    raw = model.decision_function(query)
    np.testing.assert_allclose(raw, np.mean([m.decision_function(query) for m in members], axis=0))
    np.testing.assert_allclose(model.predict_proba(query)[:, 1], 1/(1+np.exp(-raw)))
    np.testing.assert_array_equal(model.predict(query), np.where(raw > 0., "yes", "no"))
    base, phi = model.explain(query, reference=ref)
    truth = [_raw_game(model, query, r) for r in np.atleast_2d(ref)]
    np.testing.assert_allclose(base, np.mean([b for b, _ in truth]), atol=1e-12)
    np.testing.assert_allclose(phi, np.mean([p for _, p in truth], axis=0), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(base+phi.sum(axis=1), raw, atol=1e-12)
    if not ensemble:
        with pytest.raises(ValueError):
            model.explain(query, reference=ref, groups=np.arange(5))


def test_no_categorical_fields_reproduce_offset_and_validation_prefix():
    x, y, _ = _data()
    v, z, _ = _data(258)
    options = dict(n_estimators=16, max_depth=5, feature_fraction=.6, random_state=123, patience=3)
    kwargs = dict(groups=GROUPS, eval_set=(v, 1-z))
    model = LoomBoost(**options).fit(x, y, **kwargs)
    old = OffsetBoost(**options).fit(x, y, **kwargs)
    assert model.n_estimators_ < model.evaluated_
    for key in ("rules_", "values_", "energy_", "validation_curve_"):
        np.testing.assert_array_equal(getattr(model, key), getattr(old, key))
    np.testing.assert_array_equal(model.levels_[..., :8], old.levels_)
    np.testing.assert_array_equal(model.decision_function(v), old.decision_function(v))
    np.testing.assert_array_equal(model.explain(v[:7], reference=v[-1])[1],
                                  old.explain(v[:7], reference=v[-1])[1])


def test_invalid_parameters_and_inputs():
    x, y, _ = _data()
    for params in (dict(max_pairs=-1), dict(max_pairs=True), dict(pair_targets=1),
                   dict(coupled=1), dict(strength=np.inf), dict(feature_fraction=0.),
                   dict(random_state=True)):
        with pytest.raises(ValueError):
            LoomBoost(n_estimators=1, **params).fit(x, y)
    for kwargs in (dict(cats=[0, 0]), dict(cats=[5]), dict(groups=GROUPS[:-1]),
                   dict(eval_set=(x, y+1))):
        with pytest.raises(ValueError):
            LoomBoost(n_estimators=1).fit(x, y, **kwargs)
    with pytest.raises(ValueError):
        LoomBoostEnsemble(n_estimators=1).fit(x, y, eval_set=None)
    for seed in (True, None, -1):
        with pytest.raises(ValueError):
            LoomBoostEnsemble(n_estimators=1, random_state=seed).fit(x, y, eval_set=(x, y))
