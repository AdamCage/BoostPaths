"""084. Cross-check the diagnostic against PulsePath at the point of selection."""
import numpy as np
import pytest

from boostpaths import pulse
from research.recovery084.run import exposure, margin, work, N


def test_uniform_exposure_with_all_small_orders_and_repeats():
    assert exposure(8, 4) == 1.
    assert exposure(10, 4) == pytest.approx(1 - (209/210)**96)
    assert exposure(80, 4, 30) == pytest.approx(0.001819, abs=2e-6)
    for args in ((2, 4), (5, 1), (12, 4, 0)):
        with pytest.raises(ValueError):
            exposure(*args)


def test_margin_ignores_constants_and_respects_the_known_mean():
    x = np.tile([[1., -1, 1, -1], [1., 1, -1, -1], [1., 1, 1, 1]], (1, 256))
    assert margin(x, .8*x[0], 0) > 0
    assert margin(x, .8*x[0], 1) < 0
    assert margin(x, .8*x[0], 2) == -np.inf
    assert margin(x, x[0]*0, 0) < 0


@pytest.mark.parametrize("p", [8, 10, 40])
def test_first_product_screen_matches_model(monkeypatch, p):
    expected = work((p, 2))
    rng = np.random.default_rng([84011, p, 2])
    x = rng.normal(size=(N, p))
    columns = rng.permutation(p)
    flip = rng.random(N) < .1
    seed = int(rng.integers(2**30))
    original = pulse.best_products
    captured = []

    def spy(signs, dictionary, residual, hessian, l2):
        winner = original(signs, dictionary, residual, hessian, l2)
        captured.append((dictionary, winner))
        return winner

    monkeypatch.setattr(pulse, "best_products", spy)
    for row in expected:
        k = row["order"]
        cuts = row["shift"] * (-1.)**np.arange(k)
        label = np.prod(np.where(x[:, columns[:k]] > cuts, 1, -1), axis=1)
        pulse.PulsePath(n_estimators=1, random_state=seed).fit(x, (label > 0) ^ flip)
        groups, winner = captured.pop()
        truth = np.sort(columns[:k])
        block = groups[(groups >= 0).sum(axis=1) == k, :k]
        assert bool((block == truth).all(axis=1).any()) == row["included"]
        assert np.array_equal(groups[winner[k-2], :k], truth) == row["natural"]
