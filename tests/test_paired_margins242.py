"""Verify selected margins against independent prefix fits on synthetic inputs."""

import numpy as np
import pytest

from boostpaths.context_paths import model as context
from boostpaths.hinge_paths import model as old
from boostpaths.main_effects import model as main
from boostpaths.paired_paths.margins import build_paths
from boostpaths.partition_table import _encode
from boostpaths.refit_paths import model as refit
from boostpaths.scale_paths import trajectory
from boostpaths.scale_paths.ensemble import Fitter


def _sample(width, validation, length):
    rng = np.random.default_rng(242011)
    n = 530 + validation
    x = rng.normal(size=(n, width))
    x[:, -1] = 17.
    x[:, 2] = np.round(x[:, 2], 1)
    y = (x[:, 0] + x[:, 2]*x[:, 3] + rng.normal(size=n) > .3).astype(int)
    va = rng.permutation(n)[:validation]
    tr = np.setdiff1d(np.arange(n), va)
    return Fitter(x, y, tr, va, 83, length)


def _prefix(bank, specs, name, n):
    """Rebuild the inner fit from scratch via the original unmonitored trainer."""
    i = {"context": 0, "route": 1, "slot2": 2, "axis": 3, "shrink": 3,
         "smooth": 4, "slot5": 5}.get(name, 1)
    args = bank.inner, bank.y[bank.tr], bank.seed+i, n
    if name == "context":
        fit = context._train(*args, "axis")[0]
    elif name == "smooth":
        fit = main._train(*args, specs[i], "smooth")[0]
    elif name in old.RECIPES:
        fit = old._train(*args, name)[0]
    elif name in ("route", "axis", "shrink"):
        fit = refit._train(*args, specs[i], "axis" if name == "route" else name)[0]
    else:
        fit = trajectory.train(*args, specs[i])[0]
    z = _encode(bank.x[bank.va], fit[1])
    return trajectory.predict(fit, z)


def _check_path(bank, specs, name, path, expected):
    assert path.rounds == expected.rounds
    assert path.count == expected.count
    np.testing.assert_array_equal(path.gates, expected.gates)
    np.testing.assert_array_equal(path.curve, expected.curve)
    assert path.margin.shape == (len(bank.va),)
    assert path.margin.dtype == np.float64 and np.isfinite(path.margin).all()
    loss = np.mean(np.logaddexp(0., path.margin)-bank.y[bank.va]*path.margin)
    assert loss == path.curve[path.rounds-1]
    np.testing.assert_array_equal(path.margin, _prefix(bank, specs, name, path.rounds))
    np.testing.assert_array_equal(trajectory.predict(path.fit, bank.full[0]),
                                  trajectory.predict(expected.fit, bank.full[0]))


@pytest.mark.parametrize("width,validation", [(8, 7), (69, 431)])
def test_shared_and_alternative_paths_match_241(width, validation):
    bank = _sample(width, validation, 11)
    specs = old.HingePathBoost()._specs()
    names = ("route", *old.RECIPES, "shrink")
    paths, trace, start, pieces = build_paths(bank, specs, components=names)
    original, expected_trace, expected_start = refit.shared_paths(bank, specs)
    assert trace == expected_trace and start == expected_start
    assert paths[1] is None and paths[3] is None and len(paths) == 6
    assert tuple(pieces) == (*names, "axis")
    for i, name in ((0, "context"), (2, "slot2"), (4, "smooth"), (5, "slot5")):
        _check_path(bank, specs, name, paths[i], original[i])
    for name, (path, details) in pieces.items():
        expected, report = old.make_path(bank, specs, name)
        assert details == report
        _check_path(bank, specs, name, path, expected)


def test_default_bundle_reconstructs_both_fitted_models():
    bank = _sample(17, 143, 13)
    specs = old.HingePathBoost()._specs()
    shared, context_trace, start_trace, pieces = build_paths(bank, specs)
    assert tuple(pieces) == ("route", "hinge", "axis")
    groups = np.arange(bank.x.shape[1]) % 8
    query = np.random.default_rng(701).normal(size=(41, len(groups)))
    for mode in ("axis", "hinge"):
        def estimator():
            return old.HingePathBoost(n_estimators=bank.length, random_state=bank.seed, mode=mode)

        model = estimator()
        model.context_, model.start_ = context_trace, start_trace
        current = shared.copy()
        model._finish(bank, current, groups, np.array([0, 1]), specs, pieces, copy=True)
        baseline = estimator().fit(bank.x, bank.y, validation_indices=bank.va, groups=groups)
        np.testing.assert_array_equal(model.rounds_, baseline.rounds_)
        np.testing.assert_array_equal(model.weights_, baseline.weights_)
        np.testing.assert_array_equal(model.decision_function(query), baseline.decision_function(query))
        assert model.refinement_ == baseline.refinement_
        matrix = np.column_stack([p.margin for p in current])
        losses = np.logaddexp(0., matrix)-bank.y[bank.va, None]*matrix
        np.testing.assert_allclose(losses.mean(axis=0), model.validation_loss_, rtol=0., atol=2e-15)


def test_flat_curves_select_an_interior_prefix_and_stop_early():
    x = np.ones((120, 4))
    y = np.arange(len(x)) % 2
    bank = Fitter(x, y, np.arange(90), np.arange(90, 120), 17, 100)
    paths, _, _, pieces = build_paths(bank, old.HingePathBoost()._specs())
    for path in [p for p in paths if p is not None] + [v[0] for v in pieces.values()]:
        assert 1 < path.rounds < len(path.curve) == 51
        np.testing.assert_array_equal(path.margin, np.zeros(30))


def test_changed_validation_law_keeps_the_selected_nonconstant_prefix():
    x = np.random.default_rng(44).normal(size=(401, 6))
    y = (x[:, 0] > 0).astype(int)
    y[300:] = 1-y[300:]
    bank = Fitter(x, y, np.arange(300), np.arange(300, 401), 17, 85)
    specs = old.HingePathBoost()._specs()
    paths, _, _, pieces = build_paths(bank, specs)
    checks = [(name, path) for name, (path, _) in pieces.items()]
    checks.extend((name, paths[i]) for i, name in ((0, "context"), (4, "smooth")))
    for name, path in checks:
        assert path.rounds < len(path.curve) < bank.length
        assert path.curve[path.rounds-1] < path.curve[-1]
        np.testing.assert_array_equal(path.margin, _prefix(bank, specs, name, path.rounds))


def test_single_component_and_invalid_configuration():
    bank = _sample(8, 80, 2)
    specs = old.HingePathBoost()._specs()
    assert tuple(build_paths(bank, specs, components=("hinge",))[3]) == ("hinge", "axis")
    with pytest.raises(ValueError):
        build_paths(bank, specs, components=("invalid",))
    with pytest.raises(ValueError):
        build_paths(bank, specs[::-1])
