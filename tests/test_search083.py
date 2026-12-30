"""Independent replay of the small grid inside the extended grid."""
import numpy as np
import pytest

from research.fast076.certificate import choose, penalty
from research.search083.run import MODELS, bench, candidate, configs


def test_rank_two_calibration_and_no_displacement():
    w = penalty(8)**2
    assert w-2-2*np.log(w/2) == pytest.approx(2*np.log(8/0.05))
    base = np.zeros(400)
    h = np.ones((3, len(base)))
    y = np.arange(len(base)) % 2
    d, b = choose(base, base, h, y)
    assert b == 0
    np.testing.assert_array_equal(d, 0)
    d, b = choose(base, base, h, np.ones_like(y))
    assert b > 0
    assert (d + np.log(2)-np.logaddexp(0, d)).sum() >= b
    for args in ((0,), (1, 0.), (3, 1.), (1.1,)):
        with pytest.raises(ValueError):
            penalty(*args)


@pytest.mark.parametrize("name", MODELS)
def test_six_paths_contain_published_pair(name):
    rng = np.random.default_rng(1083)
    x = rng.normal(size=(380, 7))
    y = (rng.normal(size=len(x)) < x[:, 0]-x[:, 2]).astype(int)
    test = rng.normal(size=(48, 7))
    tr, val = bench.split(x, y, 44)
    assert len(configs(name, len(tr), 44)) == 6
    predict, details = candidate(name, x, y, tr, val, 44)
    short, full = predict(test)
    prior, recorded = bench.member(name, 44, x, y, test)
    np.testing.assert_array_equal(short, prior)
    assert details["rounds"][:2] == recorded["rounds"]
    assert details["prior_weights"] == recorded["weights"]
    assert sum(details["weights"]) == pytest.approx(1.0)
    assert np.isfinite(full).all()
