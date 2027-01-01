"""Shape, scale and stability of a calibrated top field set."""
import numpy as np
import pytest

from boostpaths.crest_paths.calibrate import RankLoss
from research.carte258.measure import retained


def test_quadratic_penalty_decreases_without_an_explanation_change():
    effects = np.broadcast_to(np.array([1., .5]), (8, 3, 2))
    panel = RankLoss(effects[..., None])
    scores = []
    for t in (1., .5):
        w = np.array([t])
        violations, _ = panel.separate(w)
        assert np.all(violations < 0.)
        scores.append(w @ panel.gram @ w+6*np.mean(np.maximum(violations, 0.)**2))
        assert np.allclose(np.abs(t*effects).max(axis=-1)/np.abs(t*effects).sum(axis=-1), 2/3)
        assert retained(t*effects, np.zeros(8), 1, False) == 3
    assert scores == pytest.approx([.20, .05])


def test_a_positive_scale_preserves_fixed_and_free_reference_games():
    rng = np.random.default_rng(265)
    phi, base = rng.normal(size=(8, 40, 6)), rng.normal(size=8)
    for fixed in (False, True):
        for factor in (.25, 2., 4.):
            assert (retained(phi, base, 3, fixed)
                    == retained(factor*phi, factor*base+1., 3, fixed))


def test_opposite_robust_sets_need_not_remain_robust_after_averaging():
    phi = np.broadcast_to(np.array([2., .8, -.3]), (8, 12, 3))
    assert retained(phi, np.ones(8), 2, False) == 12
    assert retained(-phi, np.ones(8), 2, False) == 12
    assert retained((phi-phi)*.5, np.ones(8), 2, False) == 0
