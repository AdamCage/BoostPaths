"""Direct integer capacities and independent constrained logit fits for study 236."""

from decimal import Decimal, localcontext
from itertools import product
from math import comb, log, prod

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit, xlogy
from scipy.stats import chi2_contingency

from boostpaths.feasible_paths.score import attainable, evidence


def _capacity(n):
    return sum(prod(comb(b, r) for b in n) for r in range(min(n) + 1))


@pytest.mark.parametrize("cells,entries", [(4, range(7)), (8, (0, 1, 2)), (16, (1, 2))])
def test_capacity_by_direct_combinations(cells, entries):
    for n in product(entries, repeat=cells):
        assert attainable(np.array(n, np.int64)) == (_capacity(n) >= 200)


@pytest.mark.parametrize("cells", [4, 8, 16])
def test_capacity_exact_threshold_and_overflow(cells):
    for last in (198, 199, 200):
        n = np.ones(cells, np.int64)
        n[-1] = last
        assert attainable(n) == (last >= 199)
    n = np.full(cells, 8192 // cells, np.int64)
    assert _capacity(n.tolist()) > 2**64
    assert attainable(n)
    n[-1] = 0
    assert not attainable(n)


def _primal(n, z):
    """Fit the entire one-sided null in a Walsh basis by bounded optimization."""
    m = len(n)
    odds = np.array([j.bit_count() % 2 == 1 for j in range(m)])
    table = np.array([[z[b].sum(), (n[b] - z[b]).sum()] for b in (odds, ~odds)])
    marginal = chi2_contingency(table, correction=False, lambda_="log-likelihood")[0]
    sign = int(np.sign(table[0, 0] * table[1, 1] - table[1, 0] * table[0, 1]))
    if not sign:
        return 0., 0., 0

    # Every lower-order coefficient is free. The last column points towards
    # the proposed interaction, so its coefficient is nonpositive under H0.
    basis = np.array([[(-1.)**((j & mask).bit_count()) for mask in range(m)]
                      for j in range(m)])
    basis[:, -1] = sign * np.where(odds, 1., -1.)

    def objective(beta):
        eta = basis @ beta
        return n @ np.logaddexp(0., eta) - z @ eta, basis.T @ (n * expit(eta) - z)

    result = minimize(objective, np.zeros(m), jac=True, method="L-BFGS-B",
                      bounds=[(None, None)] * (m - 1) + [(None, 0.)],
                      options={"gtol": 1.e-9, "ftol": 1.e-14, "maxls": 64, "maxiter": 500})
    assert result.success, result.message
    saturated = (xlogy(z, z / n) + xlogy(n - z, (n - z) / n)).sum()
    return marginal, 2. * (saturated + result.fun), sign


@pytest.mark.parametrize("cells", [4, 8, 16])
def test_primal_against_bisection(cells):
    rng = np.random.default_rng(236011 + cells)
    seen = set()
    for _ in range(24):
        n = rng.integers(8, 240, cells)
        z = rng.integers(1, n)
        marginal, interaction, sign = evidence(n, z)
        expected = _primal(n, z)
        assert sign == expected[2]
        assert marginal >= 0. and interaction >= 0.
        np.testing.assert_allclose([marginal, interaction], expected[:2],
                                   atol=1.e-8, rtol=2.e-10)
        seen.add(interaction > 0.)
        # Complementing the labels or reversing one input bit flips direction.
        flip = np.arange(cells) ^ 1
        for counts, positives in ((n, n - z), (n[flip], z[flip])):
            np.testing.assert_allclose(evidence(counts, positives),
                                       (marginal, interaction, -sign), atol=1.e-10, rtol=0.)
    assert seen == {True, False}


@pytest.mark.parametrize("n,z", [
    ([400, 40, 400, 40], [40, 4, 360, 36]),    # Main effect only.
    ([400, 40, 400, 40], [40, 2, 360, 38]),    # Opposite logit contrast.
    ([0, 40, 400, 40], [0, 4, 360, 16]),       # Unidentified contrast.
    ([10, 100, 100, 100], [10, 80, 85, 5]),    # Empty favorable count.
])
def test_association_with_zero_directed_gain(n, z):
    n, z = np.array(n), np.array(z)
    marginal, interaction, direction = evidence(n, z)
    assert direction == 1 and marginal > 0. and interaction == 0.
    assert evidence(n, n - z) == pytest.approx((marginal, 0., -1))


@pytest.mark.parametrize("n,z", [
    ([0] * 4, [0] * 4),
    ([2] * 16, [2] * 16),
    ([10] * 8, [0] * 8),
    ([11, 0, 0, 7], [5, 0, 0, 2]),
    ([100] * 4, [10, 20, 20, 30]),  # No association despite a logit contrast.
])
def test_no_direction(n, z):
    assert evidence(np.array(n), np.array(z)) == (0., 0., 0)


@pytest.mark.parametrize("cells", [4, 8, 16])
def test_full_separation_at_maximum_size(cells):
    n = np.full(cells, 16384 // cells, np.int64)
    z = n * np.array([j.bit_count() % 2 for j in range(cells)])
    expected = 2. * 16384 * log(2.)
    for successes, direction in ((z, 1), (n - z, -1)):
        np.testing.assert_allclose(evidence(n, successes), [expected, expected, direction],
                                   atol=1.e-10, rtol=0.)


def test_numerically_small_but_nonzero_association():
    # The integer cross-product difference is exactly one at N=16384.
    n = np.array([4096, 4096, 4095, 4097])
    z = np.array([2048, 2048, 2048, 2049])
    marginal, _, sign = evidence(n, z)
    with localcontext() as ctx:
        ctx.prec = 60
        exact = sum(Decimal(2 * obs) * (Decimal(obs * 16384) / (row * col)).ln()
                    for row, col, obs in ((8191, 8193, 4096), (8191, 8191, 4095),
                                          (8193, 8193, 4097), (8193, 8191, 4096)))
    assert sign == 1 and marginal > 0.
    assert marginal == pytest.approx(float(exact), rel=5.e-8, abs=1.e-19)


def test_minimum_close_to_a_saturated_cell():
    # With one small favorable count, the optimum almost hits that cell's
    # boundary. Its distance is bounded by 1024 * (50 / 974)**15.
    n = np.full(16, 1024)
    z = n * np.array([j.bit_count() % 2 for j in range(16)])
    z[0] = 974
    _, interaction, sign = evidence(n, z)
    entropy = -50 * log(50 / 1024) - 974 * log(974 / 1024)
    assert sign == 1
    assert interaction == pytest.approx(2. * 14 * entropy, rel=0., abs=1.e-9)


def test_invalid_cells_and_budgets():
    for n in ([1] * 6, [-1] * 4, [2049] * 4):
        with pytest.raises(ValueError):
            attainable(np.array(n))
    for n, z in (([1] * 6, [0] * 6), ([1] * 4, [0] * 3), ([2] * 8, [-1] * 8),
                 ([2] * 4, [3] * 4), ([4097] * 4, [0] * 4)):
        with pytest.raises(ValueError):
            evidence(np.array(n), np.array(z))
