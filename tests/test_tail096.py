"""Independent checks for prefix mixing, compression, sampling and exact explanations."""
from itertools import permutations, product
from math import factorial

import numpy as np
import pytest
from scipy.special import softmax, xlogy
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.compact_six import CompactBoostSix
from boostpaths.compiled import compile_predictor
from boostpaths.contrast import Direction, eval_tree
from boostpaths.pathcontrast import path_weights
from boostpaths.retention import agreement, marginal_table, retention, select_rows, smooth
from boostpaths.tail import (TailBoost, _fit, _trace_rows, collapse, factor_prefixes,
                             solve_prefixes)
from boostpaths.tail_tree import sample_rows, train_path


def toy(n=600, p=8):
    rng = np.random.default_rng(16)
    x = rng.normal(size=(n, p))
    y = (rng.normal(size=n) < x[:, 1]+x[:, 2]*x[:, 3]-.3).astype(int)
    return x, y


@pytest.mark.parametrize("blend", [0., .1, .5, .99, 1.])
def test_primal_gap_from_exhaustive_two_prefix_grid(blend):
    y = np.array([0., 1., 1., 0.])
    f = np.array([[-2., 4., 1., 1.], [2., 1., -2., -2.]])
    loss = np.sum(np.logaddexp(0., f)-f*y, axis=1)
    prior = np.array([22., 21.])/43
    temp = .54

    def objective(w):
        logits = w@f
        ensemble = (np.logaddexp(0., logits)-logits*y).sum(axis=-1)
        return (1-blend)*(w@loss) + blend*ensemble + temp*xlogy(w, w/prior).sum(axis=-1)

    grid = np.linspace(0., 1., 50001)
    oracle = objective(np.column_stack((grid, 1-grid))).min()
    previous = np.inf
    for limit in (0, 1, 2, 8, 30, 200):
        w, gap, count = solve_prefixes([loss/len(y)], [f], y, blend, temp, limit)
        value = objective(w)
        assert count <= limit and value <= previous + 1e-12
        assert -1e-8 <= value-oracle <= gap+1e-10
        assert w.min() >= 0 and abs(sum(w)-1) < 1e-12
        previous = value
    assert abs(value-oracle) < 1e-7


def test_disjoint_priors_and_numerical_underflow():
    curves = [np.array([.6, .5, .51]), np.array([.55, .4]), np.array([500., 600.])]
    w, gap, _ = solve_prefixes(curves, None, np.zeros(37), 0., 1.)
    weights, parts = factor_prefixes(w, list(map(len, curves)), 1.)
    rounds, baseline = path_weights(curves, 37)
    np.testing.assert_allclose(weights, baseline, atol=1e-12)
    assert gap == 0 and weights[-1] == 0.
    for i, cond in enumerate(parts):
        if weights[i] > 0:
            prior = -np.log(21+np.arange(len(curves[i])))
            np.testing.assert_allclose(cond, softmax(prior-37*curves[i]), atol=1e-12)
            assert np.searchsorted(cond.cumsum(), .5)+1 == rounds[i]
        else:
            np.testing.assert_array_equal(cond, [1.])


def test_trace_row_sampling_preserves_the_replicated_loss_objective():
    ids = _trace_rows(4512, True)
    assert len(np.unique(ids)) == 4096 and min(ids) >= 0 and max(ids) < 4512
    y = np.array([1., 0., 1., 1.])
    f = np.array([[.4, -.1, .3, -.6], [1., .2, .5, .7], [.2, 1., -1., -.8]])
    loss = (np.logaddexp(0., f)-f*y).mean(axis=1)
    full = solve_prefixes([loss], [np.tile(f, 5)], np.tile(y, 5), .7, .8)
    subset = solve_prefixes([loss], [f], y, .7, .8, n_valid=20)
    np.testing.assert_allclose(full[0], subset[0], atol=1e-10)


@pytest.mark.parametrize("index", range(6))
def test_trace_matches_all_original_validation_prefixes(index):
    x, y = toy()
    source = CompactBoostSix(random_state=7)._path(index, 50)
    ref = clone(source).fit(x[100:], y[100:], eval_set=(x[:100], y[:100]), patience=4)
    path, trace = train_path(source, x[100:], y[100:], (x[:100], y[:100]), patience=4)
    np.testing.assert_array_equal(ref.validation_loss_, path.validation_loss_)
    assert len(trace) == len(path.steps_) == len(ref.validation_loss_)
    explicit = clone(ref).set_params(n_estimators=len(trace)).fit(x[100:], y[100:])
    np.testing.assert_array_equal(trace, np.stack(list(explicit.staged_decision_function(x[:100]))))
    before = np.stack(list(path.staged_decision_function(x[:12])))
    mass = np.random.default_rng(3).dirichlet(np.ones(len(trace)))
    collapse(path, mass)
    np.testing.assert_allclose(path.decision_function(x[:12]), mass@before, atol=1e-12)


def test_coverage_moves_late_mass_to_the_endpoint_and_rejects_recurrence():
    weights, mass = factor_prefixes(np.array([.3, .19, .01, .5]), [3, 1], .95)
    np.testing.assert_allclose(weights, [.5, .5])
    np.testing.assert_allclose(mass[0], [.6, .4])
    x, y = toy()
    path = TailBoost(random_state=2)._path(1, 2).fit(x, y)
    path.steps_[-1].challenger = Direction("state", np.array([0]), np.ones(1), state=1.)
    with pytest.raises(ValueError):
        collapse(path, mass[0])


def test_repeated_bits_follow_one_joint_replacement_per_column():
    rng = np.random.default_rng(201)
    x = rng.normal(size=(9, 3))
    reference = rng.normal(size=(4, 3))
    cols = np.array([0, 2, 0, 2, 1])
    cuts = np.array([.2, -.8, -.3, .3, .1])
    values = rng.normal(size=32)
    keep = np.array([.3, .5, .85])
    truth = np.zeros(len(x))
    for choices in product(range(5), repeat=3):
        q = x.copy()
        p = 1.
        for j, k in enumerate(choices):
            if k == 4:
                p *= keep[j]
            else:
                q[:, j] = reference[k, j]
                p *= (1-keep[j])/4
        truth += p*eval_tree(q, cols, cuts, values)
    smoothed = marginal_table(values, cols, cuts, reference, keep)
    np.testing.assert_allclose(eval_tree(x, cols, cuts, smoothed), truth, atol=1e-13)
    # Product semigroup for fixed reference laws, including impossible bit addresses.
    twice = marginal_table(smoothed, cols, cuts, reference, keep)
    np.testing.assert_allclose(twice, marginal_table(values, cols, cuts, reference, keep**2), atol=1e-13)


def test_smoothing_preserves_each_training_design_mean():
    x, y = toy()
    m = TailBoost(shrink=0., n_estimators=20).fit(x, y)
    q = select_rows(x)
    prior = [p.decision_function(q).mean() for p in m.estimators_]
    agreement_scores, energy = agreement(m.estimators_, q)
    retention_scores = retention(agreement_scores, energy, .1, .05)
    assert np.all((retention_scores >= 0) & (retention_scores <= 1))
    smooth(m.estimators_, q, retention_scores)
    np.testing.assert_allclose(prior, [p.decision_function(q).mean() for p in m.estimators_], atol=1e-12)


def test_systematic_gradient_sampling_is_unbiased_on_a_complete_offset_grid():
    class Fixed:
        def __init__(self, value):
            self.value = value

        def random(self):
            return self.value

    p = np.array([.05, .45, .05, .35, .1])
    draws = [sample_rows(Fixed((i+.5)/100), p, 4) for i in range(100)]
    counts = np.bincount(np.concatenate(draws))
    np.testing.assert_allclose(counts/400, p, atol=1e-15)
    values = np.array([.1, 9.3, -.5, .2, 4.])
    np.testing.assert_allclose(np.mean((values/p)[np.concatenate(draws)]), values.sum())
    assert max(map(lambda x: np.bincount(x).max(), draws)) > 1


@pytest.mark.parametrize("large", [True, False])
def test_size_boundary_keeps_sixth_family_on_refit(large):
    x, y = toy(16520, 5)
    m = TailBoost(random_state=4, large=large)
    for count in (16384, 16385):
        fit, _ = _fit(m, 5, 2, count, x, y)
        assert fit.depth == (8 if large and count > 16384 else 7)
        assert len(fit.steps_) == 2


def test_grouped_game_after_compression_smoothing_and_compilation():
    x, y = toy()
    labels = np.where(y, "yes", "no")
    model = TailBoost(random_state=41, n_estimators=17, independent=True)
    with pytest.raises(NotFittedError):
        model.predict(x)
    model.fit(x, labels, validation_indices=np.arange(100))
    groups = np.arange(8)%4
    q, ref = x[:9], x[33]
    base, phi = model.explain(q, reference=ref, groups=groups)
    brute = np.zeros_like(phi)
    for order in permutations(range(4)):
        rows = np.tile(ref, (len(q), 1))
        previous = np.full(len(q), base)
        for j in order:
            rows[:, groups == j] = q[:, groups == j]
            now = model.decision_function(rows)
            brute[:, j] += now-previous
            previous = now
    np.testing.assert_allclose(phi, brute/factorial(4), atol=1e-12)
    np.testing.assert_allclose(base+phi.sum(axis=1), model.decision_function(q), atol=1e-12)
    np.testing.assert_allclose(compile_predictor(model).predict_proba(q), model.predict_proba(q), atol=1e-12)
    assert set(model.classes_) == {"yes", "no"}
    for m in (model, clone(model).fit(x, labels, validation_indices=np.arange(100))):
        np.testing.assert_allclose(m.predict_proba(q), model.predict_proba(q))
        assert np.allclose([sum(p) for p in m.tail_weights_], 1)
        np.testing.assert_array_equal(m.rounds_, [len(p) for p in m.tail_weights_])


@pytest.mark.parametrize("params", [{"iterations": 0}, {"temperature": 0}, {"shrink": -1},
                                    {"disagreement": np.nan}, {"large": 2}, {"blend": 2},
                                    {"coverage": 0}, {"large_shrink": "x"}])
def test_reject_invalid_settings(params):
    x, y = toy()
    with pytest.raises(ValueError):
        TailBoost(**params).fit(x, y)
