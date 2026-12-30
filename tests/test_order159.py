from itertools import combinations

import numpy as np
import pytest
from scipy.special import expit

from research.order159.run import LAWS, optimal, population, risk
from research.control160.run import FIVE, duo


@pytest.mark.parametrize("law", LAWS)
def test_four_field_floor_and_dual_residual(law):
    # Directly check orthogonality to each element of the 31-dimensional basis.
    x, p, u = population(5, law)
    f = optimal(p, u)
    basis = np.array([x[:, list(indices)].prod(1) for i in range(5) for indices in combinations(range(5), i)])
    assert np.linalg.matrix_rank(basis) == 31
    np.testing.assert_allclose(basis @ u, 0)
    np.testing.assert_allclose(basis @ (expit(f)-p), 0, atol=1e-12)
    np.testing.assert_allclose(basis.T @ (basis @ f)/32, f, atol=1e-12)
    xx, pp, uu = population(9, law)
    assert risk(optimal(pp, uu), pp) == pytest.approx(risk(f, p), abs=1e-12)
    assert np.all((0 < pp) & (pp < 1))
    entropy = -(p*np.log(p)+(1-p)*np.log(1-p)).mean()
    assert risk(f, p)-entropy == pytest.approx(.091842557385 if law == "chain" else 0., abs=1e-11)


def test_control160_preserves_maximum_number_of_leaves():
    for path, _ in duo.PAIRS:
        assert len(FIVE[path][0]) == 5
        assert np.prod(FIVE[path][0]) == np.prod(duo.PATHS[path][0])
        assert FIVE[path][1:] == duo.PATHS[path][1:]
