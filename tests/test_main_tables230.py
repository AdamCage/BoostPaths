"""Synthetic packing, control path, and exact reference games for study 230."""
import json
from math import comb

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.fast_routes import CompiledAligned
from boostpaths.main_effects import MainEffectBoost, started_path
from boostpaths.main_effects.model import _tables
from boostpaths.main_effects.smooth import fit_start
from boostpaths.scale_paths import Recipe, ScalePathBoost
from boostpaths.scale_paths.ensemble import Fitter
from boostpaths.scale_paths.trajectory import prepare


PARAMS = dict(n_estimators=5, random_state=230011)
GROUPS = np.array([0, 1, 2, 1, 1, 3])


def _data():
    rng = np.random.default_rng(230021)
    x = rng.normal(size=(500, 6))
    levels = rng.integers(3, size=len(x))
    x[:, [1, 3, 4]] = np.eye(3)[levels]
    x[:, 5] = -1.
    y = (2.*x[:, 0] + x[:, 2]**2 - 3.*x[:, 1] + rng.normal(size=len(x)) > .3).astype(int)
    return x, y, np.arange(400), np.arange(400, 500)


def _bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())


def test_all_bin_counts_survive_mixed_radix_and_compilation():
    # One column of each possible size, including a nonzero constant effect.
    x = np.minimum(np.arange(256.)[:, None], np.arange(256.))
    encoded = prepare(x, 256)
    grid, cuts, sizes, _ = encoded
    effects = [np.arange(n, dtype=float) + j + 1 for j, n in enumerate(sizes)]
    tables = _tables(encoded, effects)
    assert len(tables) == 256
    assert tuple(tables[95].fanout) == (2, 6, 8)
    for j, table in enumerate(tables):
        np.testing.assert_array_equal(table.indices(grid), grid[j])
        np.testing.assert_array_equal(table.predict(grid, sizes), effects[j][grid[j]])
        assert not np.shares_memory(table.values, effects[j])
        assert len(table.fanout) <= 3 and len(table.values) <= 512
        assert np.all((table.fanout >= 2) & (table.fanout <= 8))
    effects[95][:] = 0.
    assert len(_tables(encoded, effects)) == 255

    model = MainEffectBoost()
    model.n_features_in_, model.center_, model.classes_ = 256, x[0], np.array([0, 1])
    model.weights_ = np.array([.5, .25, .125, .0625, .03125, .03125])
    model.estimators_ = [(0., cuts, sizes, tables[j::6]) for j in range(6)]
    fast = CompiledAligned().capture(model)
    weights = model.weights_[np.arange(256) % 6]
    expected = ((x + np.arange(1, 257)) * weights).sum(axis=1)
    _bits(fast.decision_function(x), expected)
    ref, phi = fast.explain(x, reference=x[0])
    _bits(ref, expected[0])
    _bits(phi, x * weights)


@pytest.mark.parametrize("explicit", [True, False])
def test_plain_is_bitwise_equal_to_scale_path(explicit):
    x, y, _, va = _data()
    y = np.where(y, "yes", "no")
    options = dict(validation_indices=va, groups=GROUPS) if explicit else {}
    model = MainEffectBoost(mode="plain", **PARAMS).fit(x, y, **options)
    control = ScalePathBoost(**PARAMS).fit(x, y, **options)
    assert model.start_["inner_tables"] == model.start_["tables"] == 0
    for attr in ("rounds_", "validation_loss_", "pruning_stats_", "aligned_counts_",
                 "weights_", "initial_weights_", "field_retention_", "field_energy_",
                 "field_scatter_", "mean_drift_", "rms_shift_", "classes_", "center_"):
        _bits(getattr(model, attr), getattr(control, attr))
    for a, b in zip(model.validation_curves_, control.validation_curves_, strict=True):
        _bits(a, b)
    for a, b in zip(model.estimators_, control.estimators_, strict=True):
        _bits(a[0], b[0])
        _bits(a[2], b[2])
        for u, v in zip(a[1], b[1], strict=True):
            _bits(u, v)
        for t, s in zip(a[3], b[3], strict=True):
            for name in ("nodes", "fanout", "routes", "values", "fields", "coords"):
                _bits(getattr(t, name), getattr(s, name))
    z = x[::17]
    _bits(model.decision_function(z), control.decision_function(z))
    _bits(model.explain(z, groups=GROUPS)[1], control.explain(z, groups=GROUPS)[1])


@pytest.mark.parametrize("mode", ["plain", "ridge", "smooth"])
def test_start_loss_uses_inner_fitted_effects_before_residual_steps(mode):
    x, y, tr, va = _data()
    # Shift the validation fold so that recomputing bins on all rows is observable.
    x[va, 0] += 3.
    bank = Fitter(x, y, tr, va, PARAMS["random_state"], 4)
    path, trace = started_path(bank, Recipe(4), mode)
    assert set(trace) == {"inner", "full", "tables", "inner_tables", "start_loss"}
    json.dumps(trace, allow_nan=False)
    bias, beta, inner = fit_start(bank.inner, y[tr], mode)
    full_bias, full_beta, full = fit_start(bank.full, y, mode)
    assert trace["inner"] == inner and trace["full"] == full
    assert trace["inner_tables"] == sum(bool(np.any(b)) for b in beta)
    assert trace["tables"] == sum(bool(np.any(b)) for b in full_beta)
    f = np.full(len(va), bias)
    for j, (cut, b) in enumerate(zip(bank.inner[1], beta, strict=True)):
        f += b[np.searchsorted(cut, x[va, j])]
    _bits(trace["start_loss"], np.mean(np.logaddexp(0., f) - y[va]*f))
    assert len(path.fit[3]) == trace["tables"] + path.rounds
    assert path.margin is None and path.count == 0
    _bits(path.fit[0], full_bias)
    prefix = path.fit[3][:trace["tables"]]
    for t, (j, b) in zip(prefix, ((i, v) for i, v in enumerate(full_beta) if np.any(v)), strict=True):
        _bits(t.predict(bank.full[0], bank.full[2]), b[bank.full[0][j]])
    if mode == "plain":
        original = bank.path(Recipe(4), 4, False)
        _bits(path.curve, original.curve)
        _bits(path.gates, original.gates)


@pytest.mark.parametrize("mode", ["ridge", "smooth"])
def test_exact_group_game_after_projection_and_compilation(mode):
    x, y, _, va = _data()
    model = clone(MainEffectBoost(mode=mode, **PARAMS))
    assert model.get_params() == dict(mode=mode, **PARAMS)
    assert model.fit(x, y, groups=GROUPS, validation_indices=va) is model
    assert model.start_["tables"] > 0
    assert len(model.estimators_[4][3]) == model.rounds_[4] + model.start_["tables"]
    fast = CompiledAligned().capture(model)
    ref = x[7]
    query = x[::61].copy()
    query[0, [1, 3, 4]] = 0.
    query[:, 0] += .15
    _bits(model.decision_function(query), fast.decision_function(query))
    _bits(model.predict_proba(query), fast.predict_proba(query))
    d = int(GROUPS.max()) + 1
    game = np.array([model.decision_function(np.where(mask & (1 << GROUPS), query, ref))
                     for mask in range(1 << d)])
    exact = np.zeros((len(query), d))
    for j in range(d):
        for mask in range(1 << d):
            if not (mask & (1 << j)):
                exact[:, j] += (game[mask | (1 << j)] - game[mask]) / (d * comb(d-1, mask.bit_count()))
    for estimator in (model, fast):
        base, phi = estimator.explain(query, reference=ref, groups=GROUPS)
        np.testing.assert_allclose(base, game[0], rtol=0., atol=1e-12)
        np.testing.assert_allclose(phi, exact, rtol=0., atol=1e-12)
        np.testing.assert_allclose(base + phi.sum(axis=1), game[-1], rtol=0., atol=1e-12)


def test_wrong_slot_or_mode_is_rejected():
    x, y, tr, va = _data()
    bank = Fitter(x, y, tr, va, 7, 1)
    with pytest.raises(ValueError):
        started_path(bank, Recipe(3), "smooth")
    with pytest.raises(ValueError):
        started_path(bank, Recipe(4, bins=32), "smooth")
    with pytest.raises(ValueError):
        MainEffectBoost(mode="unknown", n_estimators=1).fit(x, y)
