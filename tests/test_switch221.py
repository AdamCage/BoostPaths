"""Independent switch-rule, conditional validation and six-player export checks."""
from dataclasses import replace
from itertools import product
from math import comb, exp, log, prod, sqrt
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.utils import get_tags

from boostpaths.fast_routes import CompiledAligned
from boostpaths.fork_table import coordinates
from boostpaths.scale_paths import ScalePathBoost
from boostpaths.scale_paths.ensemble import Fitter
from boostpaths.scale_paths.trajectory import prepare
from boostpaths.switch_paths import SwitchRouteBoost
from boostpaths.switch_paths.model import assemble, challenge
from boostpaths.switch_paths.screen import Rule, Sign, build, confirm, pair, search


def cube(order=4):
    # A balanced factorial with reversed left sign, no univariate signal
    # on selector columns and no dependence on any benchmark generator.
    x = np.array(list(product((-1., 1.), repeat=6))*8)
    y = (np.where(x[:, :order].prod(axis=1) < 0., -x[:, 4], x[:, 5]) > 0).astype(int)
    return x, y, np.arange(384, 512)


def bits(left, right):
    a, b = np.asarray(left), np.asarray(right)
    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("order", [1, 2, 3, 4])
@pytest.mark.parametrize("orientation,left,right", list(product((-1, 1), repeat=3)))
def test_branch_table_matches_rule_for_every_sign(order, orientation, left, right):
    rng = np.random.default_rng(221)
    sizes = np.array([43, 4, 6, 9, 8, 5])
    thresholds = np.array([29, 1, 2, 6, 3, 4])
    coords = coordinates(sizes)
    before = coords.copy()
    signs = np.array(list(product((-1, 1), repeat=6)))
    corners = thresholds + (signs-1)//2
    x = np.vstack((corners, rng.integers(sizes, size=(137, 6))))
    grid = x.T.astype(np.uint8, order="C")
    cuts = [np.arange(n-1, dtype=float) for n in sizes]
    labels = rng.integers(2, size=len(x))
    cols = (0, 3, 2, 1)[:order]
    rule = Rule(Sign(4, 3, left), Sign(5, 4, right), cols, tuple(thresholds[list(cols)]), orientation)
    independent = np.where(x < thresholds, -1, 1)
    selector = orientation*independent[:, cols].prod(axis=1)
    expert = np.where(selector > 0, left*independent[:, 4], right*independent[:, 5])
    expected = 2*(selector > 0) + (expert > 0)
    np.testing.assert_array_equal(rule.regime(grid), selector)
    np.testing.assert_array_equal(rule.left.apply(grid), left*independent[:, 4])
    np.testing.assert_array_equal(rule.right.apply(grid), right*independent[:, 5])
    bias, _, _, tables = build(rule, (grid, cuts, sizes, coords), labels)
    table, = tables
    assert bias == 0.
    bits(coords, before)
    np.testing.assert_array_equal(table.indices(grid), expected)
    np.testing.assert_array_equal(table.fields, sorted((*cols, 4, 5)))
    if order == 2:
        # The 4x4 code is 4*u+v for the bin coordinates u,v in {0,3}.
        np.testing.assert_array_equal(table.routes[0, [0, 3, 12, 15]],
                                      [orientation > 0, orientation < 0, orientation < 0, orientation > 0])
    for i in range(4):
        leaf = labels[expected == i]
        assert table.values[i] == pytest.approx(log((1+sum(leaf))/(1+sum(1-leaf))))
    np.testing.assert_array_equal(table.predict(grid, sizes), table.values[expected])


def test_transfer_closest_gaps_ties_and_empty_leaves():
    rule = Rule(Sign(2, 3, 1), Sign(3, 1, -1), (0, 1), (2, 1), -1)
    old = [np.array([.5, 2., 4.])]*4
    new = [np.array([1., 3.]), np.array([-2., 0., .6]), np.array([0., 4.1]), np.array([2.])]
    moved = rule.transfer(old, new)
    assert moved == Rule(Sign(2, 2, 1), Sign(3, 1, -1), (0, 1), (1, 3), -1)
    assert rule.cuts == (2, 1) and rule.left.cut == 3
    with pytest.raises(ValueError, match="constant"):
        rule.transfer(old, [new[0], np.array([]), *new[2:]])
    grid = np.zeros((4, 5), np.uint8)
    sizes = np.full(4, 4)
    t = build(rule, (grid, old, sizes, coordinates(sizes)), np.ones(5))[3][0]
    np.testing.assert_allclose(np.sort(t.values), [0., 0., 0., log(6.)])


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_search_on_disagreements_recovers_inverted_selector(order):
    x, y, _ = cube(order)
    enc = prepare(x, 96)
    groups = np.arange(6)
    rule = search(enc, y, groups, 91)
    assert rule == Rule(Sign(4, 1, -1), Sign(5, 1, 1), tuple(range(order)), (1,)*order, -1)
    assert search(enc, y, groups, 91, "marginal") is None
    assert search(enc, y, groups, 91, "axis") == (rule if order == 1 else None)
    # Complementing the labels reverses both experts, leaving the regime intact.
    flipped = search(enc, 1-y, groups, 91)
    assert flipped == replace(rule, left=Sign(4, 1, 1), right=Sign(5, 1, -1))


def test_expert_pairs_and_exclusions_use_original_fields():
    x, y, _ = cube(2)
    x = np.column_stack((x, -x[:, 4], x[:, 5]))
    grid, cuts, sizes, coords = encoded = prepare(x, 96)
    groups = np.array([0, 1, 2, 3, 4, 5, 4, 5])
    experts = pair(grid, sizes, y, groups, np.arange(len(y)))
    assert experts == (Sign(4, 1, -1), Sign(5, 1, 1))
    # If the first signal is assigned to an expert field it must leave the selector pool.
    assert search(encoded, y, groups, 12).columns == (0, 1)
    groups[0] = 4
    assert search(encoded, y, groups, 12) is None
    groups[5] = groups[7] = 4
    assert pair(grid, sizes, y, groups, np.arange(len(y))) is None
    assert search((grid, cuts, sizes, coords), y, groups, 12) is None


def test_holdout_changes_cannot_affect_candidate_or_training_grid():
    x, y, va = cube()
    tr = np.arange(384)
    bank = Fitter(x, y, tr, va, 7, 2)
    candidate, accepted = challenge(bank, np.arange(6), "switch", .01)
    assert candidate is not None and accepted["passed"]
    assert accepted["loss"] == pytest.approx(log(98./97.))
    # Change every validation response. The frozen orientation must now fail.
    bad = y.copy()
    bad[va] = 1-y[va]
    _, failed = challenge(Fitter(x, bad, tr, va, 7, 2), np.arange(6), "switch", .01)
    assert failed["proposal"] == accepted["proposal"]
    assert failed["statistic"] == -accepted["statistic"] and not failed["passed"]
    # Also change the held-out covariates enough to alter the full refit grid.
    z = x.copy()
    z[va] = np.random.default_rng(5).normal(size=(len(va), 6))*17.
    other = Fitter(z, bad, tr, va, 7, 2)
    assert not np.array_equal(bank.full[2], other.full[2])
    _, result = challenge(other, np.arange(6), "switch", .01)
    assert result["proposal"] == accepted["proposal"]


def test_conditional_centering_and_hoeffding():
    rule = Rule(Sign(1, 1, 1), Sign(2, 1, 1), (0,), (1,), 1)
    # Each disagreement stratum has a different regime frequency. Agreement
    # rows have arbitrary labels and must not enter the test.
    grid = np.array([[0, 1, 1, 1, 1, 0, 0, 0, 1, 0],
                     [1, 1, 1, 1, 0, 0, 0, 0, 1, 0],
                     [0, 0, 0, 0, 1, 1, 1, 1, 1, 0]], dtype=np.uint8)
    weights = np.array([-1.5, .5, .5, .5, -1.5, .5, .5, .5, 0., 0.])
    alpha = .2
    norm = float(weights @ weights)
    threshold = sqrt(2*norm*log(1./alpha))
    # Enumerate an independent conditional null with distinct Bernoulli means.
    probability = 0.
    probs = [.18]*4 + [.78]*4
    for outcomes in product((0, 1), repeat=8):
        y = np.array([*outcomes, 0, 1])
        test = confirm(rule, grid, y, alpha)
        statistic = 2.*weights @ y
        assert test["disagree"] == 8 and test["norm"] == norm
        assert test["statistic"] == statistic and test["threshold"] == pytest.approx(threshold)
        assert test["passed"] == (statistic > threshold)
        if test["passed"]:
            probability += prod(p if v else 1.-p for p, v in zip(probs, outcomes))
    assert 0. < probability <= alpha
    for row in (0, 1):
        constant = grid.copy()
        constant[row] = 1 if row == 0 else constant[2]
        result = confirm(rule, constant, np.ones(grid.shape[1]))
        assert not result["passed"] and result["norm"] == 0. and result["statistic"] == 0.


def test_one_nat_margin_is_strict_and_replaces_only_the_worst_path():
    info = dict(passed=True, selected=False, loss=.25)
    bank = SimpleNamespace(va=np.arange(8))
    def capture(m, paths, *args, **kwargs):
        m.rules_ = m.recipes_ = tuple(range(6))
        m.paths = paths
    bank.assemble = capture
    paths = [SimpleNamespace(curve=[loss], rounds=1) for loss in (.5, .75, .375, .6, .4, .45)]
    extra = object()
    m = assemble(bank, paths, SimpleNamespace(), None, None, None, extra, info)
    assert m.switch_index_ is None and m.paths == paths and not m.switch_["selected"]
    paths[2].curve[0] = np.nextafter(.375, 1.)
    m = assemble(bank, paths, SimpleNamespace(), None, None, None, extra, info)
    assert m.switch_index_ == 1 and m.paths[1] is extra and m.switch_["selected"]
    assert m.rules_[1] is m.recipes_[1] is None
    assert all(m.paths[j] is paths[j] for j in (0, 2, 3, 4, 5))
    assert not info["selected"] and paths[1] is not extra


def test_selected_switch_export_and_exact_six_player_game():
    x, y, va = cube()
    labels = np.where(y, "yes", "no")
    model = clone(SwitchRouteBoost(n_estimators=3, random_state=91))
    assert is_classifier(model) and not get_tags(model).classifier_tags.multi_class
    assert model.get_params() == dict(n_estimators=3, random_state=91, screen="switch", alpha=.01)
    assert model.fit(x, labels, validation_indices=va) is model
    assert model.switch_["selected"] and model.switch_["passed"]
    index = model.switch_index_
    assert index == np.argmax(model.original_loss_) and model.rounds_[index] == 1
    assert model.rules_[index] is model.recipes_[index] is None
    assert len(model.estimators_) == 6 and len(model.estimators_[index][3][0].fields) == 6
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])
    np.testing.assert_array_equal(model.predict(x), labels)
    compiled = CompiledAligned().capture(model)
    z, ref = x[[0, 63, 28, 19, 34]], x[0]
    for obj in (compiled, pickle.loads(pickle.dumps(model)), pickle.loads(pickle.dumps(compiled))):
        for method in ("decision_function", "predict_proba", "predict"):
            bits(getattr(obj, method)(z), getattr(model, method)(z))
    for groups in (np.arange(6), np.array([2, 1, 3, 0, 1, 2])):
        d = len(np.unique(groups))
        hybrids = np.stack([np.where(m & (1 << groups), z, ref) for m in range(1 << d)])
        game = model.decision_function(hybrids.reshape(-1, 6)).reshape(1 << d, len(z))
        b, phi = model.explain(z, reference=ref, groups=groups)
        b0, phi0 = compiled.explain(z, reference=ref, groups=groups)
        bits(b, b0)
        bits(phi, phi0)
        np.testing.assert_allclose(game[0], b, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(game[-1], b+phi.sum(1), atol=1e-12, rtol=0.)
        for j in range(d):
            bit = 1 << j
            expected = sum((game[m | bit]-game[m])/(d*comb(d-1, m.bit_count()))
                           for m in range(1 << d) if not m & bit)
            np.testing.assert_allclose(phi[:, j], expected, atol=1e-12, rtol=0.)


@pytest.mark.parametrize("scenario", ["few", "flat", "opposite", "marginal", "axis"])
def test_bitwise_fallback(scenario):
    x, y, va = cube()
    if scenario == "few":
        x, y, va = x[:112], y[:112], np.arange(90, 112)
    elif scenario == "flat":
        x[:] = 0.
    elif scenario == "opposite":
        y[va] = 1-y[va]
    method = scenario if scenario in ("marginal", "axis") else "switch"
    opts = dict(n_estimators=3, random_state=91)
    ref = ScalePathBoost(**opts).fit(x, y, validation_indices=va)
    m = SwitchRouteBoost(**opts, screen=method).fit(x, y, validation_indices=va)
    assert m.switch_index_ is None and not m.switch_["selected"]
    assert (m.switch_["proposal"] is not None) == (scenario == "opposite")
    for name in ("weights_", "rounds_", "validation_loss_", "aligned_counts_", "pruning_stats_",
                 "field_retention_", "field_scatter_", "field_energy_"):
        bits(getattr(m, name), getattr(ref, name))
    for a, b in zip(m.estimators_, ref.estimators_, strict=True):
        for left, right in zip(a[3], b[3], strict=True):
            for field in ("nodes", "routes", "fanout", "fields", "coords", "values"):
                bits(getattr(left, field), getattr(right, field))
    bits(m.decision_function(x), ref.decision_function(x))
    bits(m.predict_proba(x), ref.predict_proba(x))
    bits(m.explain(x[:6])[1], ref.explain(x[:6])[1])


@pytest.mark.parametrize("kw", [
    dict(alpha=0.), dict(alpha=1.), dict(alpha=True), dict(alpha=np.nan), dict(alpha="small"),
    dict(screen=None), dict(screen="unknown"), dict(n_estimators=False), dict(random_state=-1),
])
def test_invalid_options(kw):
    with pytest.raises(ValueError):
        SwitchRouteBoost(**kw).fit(*cube()[:2])


def test_invalid_data_and_screen():
    x, y, va = cube()
    m = SwitchRouteBoost(n_estimators=2)
    with pytest.raises(NotFittedError):
        m.predict(x)
    with pytest.raises(ValueError, match="binary"):
        m.fit(x, np.arange(len(x)) % 3)
    with pytest.raises(ValueError, match="field"):
        m.fit(x, y, groups=np.arange(6)+1)
    with pytest.raises(ValueError, match="validation"):
        m.fit(x, y, validation_indices=[va[0], va[0]])
    with pytest.raises(ValueError, match="Unknown screen"):
        search(prepare(x, 96), y, np.arange(6), 91, method="unknown")
    with pytest.raises(ValueError, match="alpha"):
        confirm(None, None, y, alpha=1.)
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        m.fit(x, y)
