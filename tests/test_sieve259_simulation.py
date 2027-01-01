"""Independent checks for the fixed, synthetic scoring design."""
from math import log, sqrt

import numpy as np
import pytest
from scipy.special import expit

from research.relay259 import simulation as sim


def test_frozen_plan_draws_and_overlapping_truth():
    assert sim.hash_file(sim.PLAN) == sim.PLAN_SHA
    expected = np.random.default_rng(259037).random((640, 768))
    np.testing.assert_array_equal(sim.draws(), expected)
    null, alt = map(sim.Design, ("null", "alternative"))
    assert null.row_matrix.shape == (8448, 24)
    np.testing.assert_array_equal(np.bincount(null.group), np.tile([4, 8, 12, 20], 192))
    np.testing.assert_array_equal(null.row_matrix, alt.row_matrix)
    windows = alt.matrix > 0
    assert (windows.sum(0) == 5).all()
    assert ((windows & np.roll(windows, 1, axis=1)).sum(0) == 4).all()
    np.testing.assert_allclose(expit(null.base), null.truth)
    np.testing.assert_allclose(expit(alt.base + alt.matrix[:, 0]), alt.truth)
    np.testing.assert_allclose(alt.prob, np.r_[np.full(160, .12), np.full(608, .02)])
    assert null.oracle == 0.
    expected_kl = .12*log(.12/.02) + .88*log(.88/.98)
    assert alt.oracle == pytest.approx(5*352*expected_kl)


def test_hoeffding_has_the_full_single_method_budget():
    design = sim.Design("alternative")
    y = (sim.draws()[0] < design.prob)[design.group]
    widths_squared = 40*(4**2 + 8**2 + 12**2 + 20**2)
    jump = log(.12/.88) - log(.02/.98)
    charges = design.charges(y)
    assert tuple(charges) == sim.METHODS
    np.testing.assert_allclose(charges["hoeffding"], jump*sqrt(widths_squared*log(24/.05)/2))
    assert (charges["loose"] == 0.).all()
    assert np.any(charges["rows"] != charges["sieve"])


@pytest.mark.parametrize("scenario", sim.SCENARIOS)
def test_compressed_objective_and_gradient_equal_full_rows(scenario):
    a = sim.Design(scenario)
    y = (sim.draws()[2] < a.prob)[a.group]
    p = a.prob[a.group]
    means = y.reshape(24, 352).mean(1)
    beta = np.linspace(.01, .85, 24)
    d = a.row_matrix @ beta
    full_change = np.logaddexp(0., a.row_base) - np.logaddexp(0., a.row_base+d)
    assert a.gain(a.matrix @ beta) == pytest.approx((full_change+p*d).sum())
    for penalty in a.charges(y).values():
        full = (full_change+y*d).sum() - beta @ penalty
        compact = (a.init-np.logaddexp(0., a.base+a.matrix @ beta)+means*(a.matrix @ beta)).sum()
        assert full == pytest.approx(352*(compact - beta @ (penalty/352)))
        grad = a.row_matrix.T @ (y-expit(a.row_base+d)) - penalty
        compact_grad = a.matrix.T @ (means-expit(a.base+a.matrix @ beta)) - penalty/352
        np.testing.assert_allclose(grad, 352*compact_grad)


def test_no_events_leave_every_rule_at_zero():
    result = sim.Design("alternative").evaluate(np.ones(768))
    for row in result.values():
        assert row == dict(gain=0., active=False, missed=False, overclaim=False, harm=False)
