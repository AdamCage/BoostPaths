"""Independent optimality and gap checks in the original parameterizations."""
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq, root
from scipy.special import expit, logit

from boostpaths.strand_paths import solver


def _quadratic(gram, rhs, p, diagonal):
    """Enumerate faces in theta, without the solver's column normalization."""
    keep = np.diag(gram) > 1.e-6
    q2 = np.diag(gram)[keep]
    a = np.diag(q2) if diagonal else gram[np.ix_(keep, keep)]
    ridge = .02*q2
    a = a+np.diag(ridge)
    charge = 2.5*np.sqrt(2.)*p*(1.-p)
    b = rhs[keep]-charge*np.sqrt(q2)

    def loss(x):
        return .5*x @ a @ x - b @ x

    candidates = []
    for mask in product((False, True), repeat=len(b)):
        idx = np.flatnonzero(mask)
        x = np.zeros(len(b))
        if idx.size:
            x[idx] = np.linalg.solve(a[np.ix_(idx, idx)], b[idx])
        if np.all(x >= 0.):
            candidates.append(x)
    optimum = min(candidates, key=loss)
    theta, report = solver.components(gram, rhs, p, diagonal=diagonal)
    assert np.all(theta >= 0.)
    np.testing.assert_array_equal(theta[~keep], 0.)
    assert report["eligible"] == len(b)
    assert report["active"] == np.count_nonzero(theta)
    assert report["charge"] == pytest.approx(charge)
    x = theta[keep]
    assert report["value"] == pytest.approx(loss(x), abs=1.e-11, rel=1.e-12)
    # The tangent can move to the boundary or to its free stationary point.
    grad = a @ x-b
    gain = np.where(grad > ridge*x, x*grad-.5*ridge*x*x, .5*grad**2/ridge)
    gap = report["gap"]
    assert gap == pytest.approx(gain.sum(), abs=1.e-13, rel=1.e-8)
    assert 0. <= gap
    assert .5*ridge @ (x-optimum)**2-1.e-10 <= loss(x)-loss(optimum) <= gap+1.e-10
    return theta, report, loss(optimum)


@pytest.mark.parametrize("diagonal", [False, True])
def test_component_face_enumeration_with_aliases_and_unequal_scales(diagonal):
    rng = np.random.default_rng(261011)
    for p in (0., .19, .5, 1.):
        # Singular, including positive duplicates and an opposite column.
        a = rng.normal(size=(11, 4))
        a = np.column_stack((a, 2*a[:, 0], -a[:, 1], np.zeros(len(a))))
        gram = a.T @ a
        rhs = a.T @ (1.4*a[:, 0]-.7*a[:, 1]+rng.normal(size=len(a)))
        theta, report, optimum = _quadratic(gram, rhs, p, diagonal)
        assert optimum < -1. and report["gap"] < 1.e-7
        assert theta[0] > 0. and theta[1] == 0.
        assert theta[0] == pytest.approx(2*theta[4], abs=2.e-6)
        assert report["eligible"] == 6


def test_closed_form_duplicate_components_and_diagonal_control():
    p = .25
    scale = np.array([3., 1., 10.])
    rhs = 2.*scale
    excess = 2.-2.5*np.sqrt(2.)*p*(1.-p)
    for diagonal, divisor in [(False, 3.02), (True, 1.02)]:
        theta, report, _ = _quadratic(np.outer(scale, scale), rhs, p, diagonal)
        np.testing.assert_allclose(theta*scale, excess/divisor, atol=1.e-10, rtol=0.)
        assert report["value"] == pytest.approx(-1.5*excess**2/divisor)
        assert report["active"] == 3 and report["gap"] < 1.e-15


def test_component_cutoffs_empty_dictionary_and_charge_at_zero():
    for q in (np.array([]), np.array([0., .0001, .001]), np.array([.002, 2., 4.])):
        theta, record, _ = _quadratic(np.diag(q*q), q/2., .5, False)
        assert not theta.any() and record["value"] == record["gap"] == 0.
    # An eligible column with a sub-threshold coefficient gets zeroed.
    # The certificate must then use the gradient at zero.
    theta, record = solver.components([[4.]], [1.e-9], 0.)
    assert theta[0] == 0. and record["active"] == 0 and record["eligible"] == 1
    assert record["gap"] == pytest.approx(.5*(5.e-10)**2/.02, abs=1.e-29)


def test_component_gap_is_valid_for_a_deliberately_unfinished_step(monkeypatch):
    x = np.array([.5, .1, .0395])
    monkeypatch.setattr(solver, "minimize", lambda *a, **k: SimpleNamespace(x=x.copy()))
    gram = np.eye(3)
    b = np.array([1., -1., .04])
    theta, record, optimum = _quadratic(gram, b, 0., False)
    np.testing.assert_array_equal(theta, x)
    assert 0.1 < record["value"]-optimum < record["gap"]


@pytest.mark.parametrize("gram,rhs,p", [
    ([[1., 0.], [1., 2.]], [1., 2.], .4),
    ([[1.]], [0., 1.], .4),
    ([[1.]], [[1.]], .4),
    ([[1.]], [np.inf], .4),
    ([[np.nan]], [0.], .4),
    ([[1.]], [0.], -1.e-6),
    ([[1.]], [0.], 1.01),
])
def test_invalid_component_input(gram, rhs, p):
    with pytest.raises(ValueError):
        solver.components(gram, rhs, p)


def _dense_logit_oracle(codes, sizes, y, g, theta, prior):
    """Dense centered contrasts, no sparse indexing or diagonal rescaling."""
    cells = [(j, k) for j in range(len(theta)) if theta[j] > 0. for k in range(sizes[j])]
    raw = np.array([[1., *(float(row[j] == k) for j, k in cells)] for row in codes])
    groups = [g == j for j in np.unique(g)]
    mean = np.mean([raw[idx].mean(axis=0) for idx in groups], axis=0)
    design = raw-mean
    design[:, 0] = 1.
    h = prior*(1.-prior)
    penalty = np.array([.05, *(max(1./9., h*h/theta[j]) for j, _ in cells)])
    w = np.array([1./np.sum(g == gi) for gi in g])

    def evaluate(x):
        logits = logit(prior)+design @ x
        losses = np.logaddexp(0., logits)-y*logits
        value = sum(losses[idx].mean() for idx in groups)+.5*penalty @ x**2
        prob = expit(logits)
        gradient = design.T @ (w*(prob-y))+penalty*x
        hessian = design.T @ np.diag(w*prob*(1.-prob)) @ design+np.diag(penalty)
        return value, gradient, hessian

    zero = np.zeros(len(penalty))
    solution = root(lambda x: evaluate(x)[1:], zero, jac=True, tol=1.e-11)
    assert np.linalg.norm(solution.fun, np.inf) < 1.e-9
    optimum = evaluate(solution.x)[0]
    tables, record = solver.logit_tables(codes, sizes, y, g, theta, prior)
    assert set(tables) == set(np.flatnonzero(theta))
    assert record["cells"] == len(cells)
    effects = np.array([tables[j][k] for j, k in cells])
    shift = record["intercept"]+mean[1:] @ effects-logit(prior)
    x = np.r_[shift, effects]
    deployed = record["intercept"]+raw[:, 1:] @ effects
    np.testing.assert_allclose(deployed, logit(prior)+design @ x, atol=1.e-13)
    value, grad, _ = evaluate(x)
    assert record["start"] == pytest.approx(evaluate(zero)[0], abs=1.e-11, rel=0.)
    assert record["value"] == pytest.approx(value, abs=1.e-11, rel=0.)
    assert record["value"] <= record["start"]+1.e-12
    gap = record["gap"]
    assert gap == pytest.approx(.5*np.sum(grad**2/penalty), abs=1.e-14, rel=1.e-8)
    assert gap >= 0.
    assert .5*penalty @ (x-solution.x)**2-1.e-11 <= value-optimum <= gap+1.e-11
    return tables, record, optimum, x, solution.x


def test_symmetric_separable_groups_have_known_nonzero_logit_solution():
    # Two groups per class, with very different row counts. At t=log(2)
    # the positive-cell likelihood derivative is -2/3 and ridge adds 2/3.
    g = np.repeat(np.arange(4), [1, 2, 4, 8])
    y = (g >= 2).astype(int)
    theta = np.array([.25**2*1.5*np.log(2.)])
    tables, report, _, _, _ = _dense_logit_oracle(y[:, None], [3], y, g, theta, .5)
    np.testing.assert_allclose(tables[0], [-np.log(2.), np.log(2.), 0.], atol=1.e-8)
    assert abs(report["intercept"]) < 1.e-10 and report["gap"] < 1.e-12


@pytest.mark.parametrize("target", [0, 1])
def test_intercept_only_and_single_class(target):
    g = np.repeat(np.arange(5), [1, 3, 5, 2, 8])
    y = np.full(len(g), target)
    prior = .23
    expected = brentq(lambda z: 5*(expit(z)-target)+.05*(z-logit(prior)), -20., 20.)
    for m in [0, 1]:
        tables, report, _, _, _ = _dense_logit_oracle(
            np.zeros((len(g), m), int), [1]*m, y, g, np.zeros(m), prior)
        assert not tables and report["cells"] == 0
        assert report["intercept"] == pytest.approx(expected, abs=1.e-7)
        assert report["gap"] < 1.e-11


def _example():
    g = np.repeat(np.arange(7), [11, 1, 2, 3, 2, 4, 1])
    i = np.arange(len(g))
    codes = np.column_stack((g == 0, i % 2, i % 3, g % 3, g*0)).astype(int)
    y = ((g == 0) | (i % 5 == 0)).astype(int)
    return codes, [2, 2, 4, 3, 1], y, g, np.array([.95, 0., .003, .023, .2]), .17


def test_logit_offsets_unseen_cells_inactive_capped_and_replicated_groups():
    codes, sizes, y, g, theta, prior = _example()
    tables, report, _, x, optimum = _dense_logit_oracle(codes, sizes, y, g, theta, prior)
    np.testing.assert_allclose(x, optimum, atol=1.e-6, rtol=0.)
    assert report["gap"] < 1.e-8 and report["steps"] > 0
    assert abs(report["intercept"]-logit(prior)-x[0]) > .1
    assert tables[2][-1] == 0.  # never seen
    assert abs(tables[4][0]) < 1.e-12  # always seen, zero after centering
    for table in tables.values():
        assert abs(table.sum()) < 2.e-6  # ridge resolves each constant direction
    # Change an inactive column, an already capped variance and the size of
    # one group without changing its empirical distribution.
    ix = np.repeat(np.arange(len(y)), np.where(g == 2, 4, 1))[::-1]
    codes[:, 1] = 0
    theta[0] *= 20.
    modified, result = solver.logit_tables(codes[ix], sizes, y[ix], g[ix], theta, prior)
    for j in tables:
        np.testing.assert_allclose(modified[j], tables[j], atol=1.e-6, rtol=0.)
    assert result["intercept"] == pytest.approx(report["intercept"], abs=1.e-6)
    assert result["value"] == pytest.approx(report["value"], abs=1.e-11)


@pytest.mark.parametrize("prior", [.03, .48, .92])
def test_logit_joint_solution_with_duplicate_and_overlapping_keys(prior):
    rng = np.random.default_rng(261)
    g = rng.permutation(np.repeat(np.arange(16), rng.integers(1, 7, 16)))
    a, b = rng.integers(2, size=(2, len(g)))
    codes = np.column_stack((a, b, 2*a+b, 1-a))
    y = (rng.random(len(g)) < np.where(a == b, .85, .3)).astype(int)
    theta = np.array([.006, .001, .08, .006])
    tables, report, value, x, optimum = _dense_logit_oracle(codes, [2, 2, 4, 2], y, g, theta, prior)
    assert report["gap"] < 1.e-8
    assert report["value"]-value < 1.e-9
    # In weakly regularized directions nearly equal losses need not imply
    # six-digit coefficient agreement. Even the intercept has curvature .05.
    assert .025*np.sum((x-optimum)**2) <= report["gap"]+1.e-13
    np.testing.assert_allclose(tables[0], tables[3][::-1], atol=1.e-10)


def test_logit_gap_after_one_unconverged_gradient_step(monkeypatch):
    def one_step(fun, origin, **kwargs):
        return SimpleNamespace(x=origin-.1*fun(origin)[1], nit=1)

    monkeypatch.setattr(solver, "minimize", one_step)
    _, report, optimum, _, _ = _dense_logit_oracle(*_example())
    assert report["steps"] == 1
    assert report["start"] > report["value"] > optimum+.1
    assert report["gap"] > report["value"]-optimum
