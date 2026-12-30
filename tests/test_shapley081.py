"""081. Independent permutation oracles use only whole-model predictions."""
from copy import deepcopy
from itertools import permutations

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from boostpaths.contrast import Direction, Step, Tree
from boostpaths.pathcontrast import PathContrastBoost
from boostpaths.pulse import PulseBoost
from boostpaths.shapley import explain_shapley


GROUPS = np.array([2, 0, 1, 3, 2, 0])


@pytest.fixture(scope="module")
def mixed():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(250, 6))
    y = (x[:, 0]*x[:, 1] + 0.5*x[:, 2] + 0.3*x[:, 3]*x[:, 4]
         + 0.2*rng.normal(size=len(x))) > 0
    fitted = PulseBoost(n_estimators=25, max_gap=1, penalty=0, random_state=1).fit(x, y)
    kinds = {s.challenger.kind for s in fitted.estimators_[1].steps_ if s.challenger}
    assert {"state", "spectral"} <= kinds
    return fitted


def _permutation_values(predict, point, ref, groups, orders):
    """Literally visit each prefix, including players with no changed bits."""
    trajectories = []
    for order in orders:
        z = ref.copy()
        trajectories.append(z.copy())
        for field in order:
            z[groups == field] = point[groups == field]
            trajectories.append(z.copy())
    logits = predict(np.array(trajectories)).reshape(len(orders), -1)
    increments = np.zeros((len(orders), groups.max()+1))
    for i, order in enumerate(orders):
        for j, field in enumerate(order):
            increments[i, field] = logits[i, j+1] - logits[i, j]
    return increments


def _full(model, x, refs, groups):
    orders = list(permutations(range(groups.max()+1)))
    result = []
    for point in x:
        scores = [_permutation_values(model.decision_function, point, ref, groups, orders)
                  for ref in refs]
        result.append(np.mean(scores, axis=(0, 1)))
    return np.array(result)


def _endpoints(model, x, refs, result):
    assert result.base == pytest.approx(model.decision_function(refs).mean(), abs=1e-12)
    np.testing.assert_allclose(result.base + result.values.sum(axis=1),
                               model.decision_function(x), atol=1e-11, rtol=0)


@pytest.mark.parametrize("decompose", [True, False])
def test_fitted_recurrent_model_against_all_permutations(mixed, decompose):
    rng = np.random.default_rng(4)
    refs = rng.normal(size=(3, 6))
    refs[2] = refs[0]  # multiplicity in the empirical background matters
    x = rng.normal(size=(3, 6))
    x[1] = refs[0]
    x[2] = refs[1]
    x[2, [0, 2]] += 1
    expected = _full(mixed, x, refs, GROUPS)
    result = explain_shapley(mixed, x, background=refs, groups=GROUPS, batch=3,
                             exact_until=4, decompose=decompose)
    _endpoints(mixed, x, refs, result)
    np.testing.assert_allclose(result.values, expected, rtol=0, atol=1e-11)
    np.testing.assert_array_equal(result.standard_error, 0)
    np.testing.assert_array_equal(result.exact, True)
    np.testing.assert_array_equal(result.evaluations, [48, 16, 36])


def _with_directions(model):
    """Force an additional neuron after the last state and linear terms on both sides."""
    copy = deepcopy(model)
    path = copy.estimators_[1]
    cols = np.array([1, 4, 3])
    weights = np.array([-0.3, 1.1, 0.7])
    path.steps_[0].challenger = Direction("linear", cols, weights, slope=-2, offset=0.3)
    path.steps_[-3].challenger = Direction("state", cols, weights, state=-0.7, slope=0.8)
    path.steps_[-2].challenger = Direction("linear", cols, weights, slope=1.5)
    path.steps_[-1].challenger = Direction("neuron", cols, weights, slope=-1.2, offset=-0.5)
    return copy


def _direct_model(model):
    copy = deepcopy(model)
    for path in copy.estimators_:
        for step in path.steps_:
            if step.challenger and step.challenger.kind in {"state", "neuron", "spectral"}:
                step.challenger = None
    return copy


def test_six_individual_players_with_linear_state_and_neuron(mixed):
    model = _with_directions(mixed)
    model.weights_ = np.array([0.3, 0.7])
    x = np.array([[8., 1., -12., 3., -15., -1.]])
    refs = np.array([[-1., 0., 0., 0., 2., 4.]])
    expected = _full(model, x, refs, np.arange(6))  # all 720 orders
    result = explain_shapley(model, x, background=refs, batch=13)
    np.testing.assert_allclose(result.values, expected, rtol=0, atol=1e-11)
    np.testing.assert_array_equal(result.evaluations, [64])
    _endpoints(model, x, refs, result)


def test_all_direct_terms_exact_without_sampling_and_zero_weight_paths(mixed):
    x = np.array([[8., 1., -12., 3., -15., -1.]])
    refs = np.array([[-1., 0., 0., 0., 2., 4.]])
    model = _direct_model(_with_directions(mixed))
    for path in model.estimators_:
        assert all(not s.challenger or s.challenger.kind.startswith(("product", "linear"))
                   for s in path.steps_)
    for current in (model, deepcopy(mixed)):
        if current is not model:
            current.weights_ = np.array([1., 0.])
        result = explain_shapley(current, x, background=refs, groups=GROUPS, exact_until=0)
        _endpoints(current, x, refs, result)
        np.testing.assert_allclose(result.values, _full(current, x, refs, GROUPS),
                                   atol=1e-11, rtol=0)
        np.testing.assert_array_equal(result.exact, True)
        np.testing.assert_array_equal(result.standard_error, 0)
        np.testing.assert_array_equal(result.evaluations, 0)


def test_discrete_switches_flip_together_even_for_repeated_feature(mixed):
    model = deepcopy(mixed)
    model.weights_ = np.array([1., 0.])
    # Columns 0 and 2 switch as one valid one-hot group, with two splits on column 0.
    # Reachable leaves for empty, A-only, B-only and full coalitions are 2, 5, 10, 13.
    table = np.full(16, 1000.)
    table[[2, 5, 10, 13]] = [1., 7., -3., 9.]
    tree = Tree(np.array([0, 2, 0, 1]), np.array([0.2, 0.5, 0.8, 0.4]), table)
    product = Direction("product3", np.arange(3), np.full(3, 0.5), slope=1.7, offset=5.)
    model.estimators_[0].steps_ = [Step(tree, product, share=1., bound=1.)]
    ref = np.array([[0., 0., 1., 0., 0., 0.]])
    x = np.array([[1., 1., 0., 0., 0., 0.]])
    result = explain_shapley(model, x, background=ref, groups=[0, 1, 0, 2, 2, 2])
    # Group A flips two product signs, so B gets the complete product change.
    np.testing.assert_allclose(result.values, [[9., -1.-3.4, 0.]], atol=1e-13)
    _endpoints(model, x, ref, result)


@pytest.mark.parametrize("decompose", [False, True])
def test_standard_errors_are_for_independent_pairs_and_averaged_references(mixed, decompose):
    model = _with_directions(mixed)
    direct = _direct_model(model)
    x = np.array([[1., 2., 3., 5., 8., -3.]])
    refs = np.array([[-1., 0., 0., 0., 2., 4.], [1., -2., 1., 0., 8., -5.]])
    pairs, seed = 13, 814
    rng = np.random.default_rng(seed)
    expected = _full(direct, x, refs, GROUPS)[0] if decompose else np.zeros(4)
    variance = np.zeros(4)

    def value(points):
        f = model.decision_function(points)
        return f - direct.decision_function(points) if decompose else f

    for ref in refs:
        active = np.unique(GROUPS[x[0] != ref])
        order = [rng.permutation(active) for _ in range(pairs)]
        reverse = [p[::-1] for p in order]
        forward = _permutation_values(value, x[0], ref, GROUPS, order)
        backward = _permutation_values(value, x[0], ref, GROUPS, reverse)
        draws = (forward + backward) / 2
        expected += draws.mean(axis=0) / len(refs)
        variance += draws.var(axis=0, ddof=1) / (pairs * len(refs)**2)
    assert np.max(variance) > 1e-7
    for batch in (2, 19, 4096):
        result = explain_shapley(model, x, background=refs, groups=GROUPS, decompose=decompose,
                                 pairs=pairs, exact_until=0, batch=batch, random_state=seed)
        _endpoints(model, x, refs, result)
        np.testing.assert_allclose(result.values[0], expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(result.standard_error[0], np.sqrt(variance), atol=1e-12, rtol=0)
        assert not result.exact[0]
        assert result.evaluations[0] == 4 + 2*pairs*(3+2)


def test_identical_references_and_row_dependent_exactness(mixed):
    ref = np.zeros((1, 6))
    x = ref.repeat(4, axis=0)
    x[1, 2] = 1
    x[2, [0, 5]] = -1
    x[3] = 2
    result = explain_shapley(mixed, x, background=ref, pairs=8, exact_until=2)
    np.testing.assert_array_equal(result.exact, [True, True, True, False])
    np.testing.assert_array_equal(result.evaluations, [0, 2, 4, 82])
    np.testing.assert_array_equal(result.values[0], 0)
    np.testing.assert_array_equal(result.standard_error[:3], 0)
    np.testing.assert_array_equal(result.values[1, [0, 1, 3, 4, 5]], 0)
    _endpoints(mixed, x, ref, result)


def test_constant_training_data():
    train = np.ones((24, 4))
    m = PathContrastBoost(n_estimators=3).fit(train, np.arange(len(train)) % 2)
    result = explain_shapley(m, train[:3], background=train[:5])
    np.testing.assert_array_equal(result.values, 0)
    np.testing.assert_array_equal(result.standard_error, 0)
    _endpoints(m, train[:3], train[:5], result)


def test_invalid_model_or_arrays(mixed):
    x = np.ones((1, 6))
    with pytest.raises(TypeError):
        explain_shapley(mixed.estimators_[0], x, background=x)
    with pytest.raises(NotFittedError):
        explain_shapley(PulseBoost(), x, background=x)
    for wrong in (x[0], x[:, :-1], x[:0], x*np.inf, x*np.nan):
        with pytest.raises(ValueError):
            explain_shapley(mixed, wrong, background=x)
        with pytest.raises(ValueError):
            explain_shapley(mixed, x, background=wrong)


@pytest.mark.parametrize("kwargs", [
    {"groups": [0, 1]}, {"groups": [0, 0, -1, 1, 2, 0]}, {"groups": [1]*6},
    {"groups": [0, 0, 1, 3, 1, 0]}, {"groups": [0.0]*6}, {"groups": [True]*6},
    {"groups": np.zeros((1, 6), int)}, {"pairs": 1}, {"pairs": 4.5},
    {"batch": 1}, {"batch": 4.5}, {"exact_until": -1}, {"exact_until": 21},
    {"decompose": "False"}, {"exact_until": False},
])
def test_invalid_settings(mixed, kwargs):
    with pytest.raises(ValueError):
        explain_shapley(mixed, np.ones((1, 6)), background=np.zeros((1, 6)), **kwargs)
