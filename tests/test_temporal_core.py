"""Check the simulated interventions against the data-generating assumptions."""
import numpy as np
import pytest
from scipy.special import expit, logit

pytest.importorskip("lightgbm")
from boostpaths import temporal_core as c, temporal_inference as a


@pytest.mark.parametrize("world", c.WORLDS)
def test_interventions_change_only_the_prescribed_factors(world):
    b = c.simulation(37, world, 0)
    assert [len(b[k].y) for k in c.PERIODS] == [1600, 1000, 2000]
    assert all(len(b[k].y) == 2400 for k in c.OUTCOMES[37])
    np.testing.assert_array_equal(b["concept"].X, b["h0"].X)
    np.testing.assert_array_equal(b["joint"].X, b["x15"].X)
    for base, changed in [("h0", "concept"), ("x15", "joint")]:
        X = b[base].X
        delta = .66*X[:,7] - .70*X[:,0] + .62*X[:,6]
        np.testing.assert_allclose(b[changed].p, expit(logit(b[base].p)+delta))
    for k in ("x05", "x10", "x15"):
        np.testing.assert_array_equal(b[k].X[:,9:], b["h0"].X[:,9:])
    seed = c.seed_for(37, world, 0)+5
    source = c.draw(world, 9600, seed)
    ix = {tuple(x):j for j,x in enumerate(source.X)}
    ids = [ix[tuple(x)] for x in b["prior"].X]
    np.testing.assert_array_equal(source.y[ids], b["prior"].y)
    np.testing.assert_allclose(expit(logit(source.p[ids])+np.log(2)), b["prior"].p)


def test_complexity_and_order_control():
    from itertools import permutations
    v = np.array([[.2]*5, [.8,-1.1,1.7,-.9,.5]])
    x = c.complexity(v)
    assert x["A"] == pytest.approx(2.)
    np.testing.assert_allclose(x["Cpi"], np.mean([c.complexity(v[:,j])["C"]
                                                  for j in permutations(range(5))]))
    assert c.complexity(np.zeros((2,5)))["relative"] == 0


def test_match_weights():
    def model(train, complexity):
        return dict(train=train, validation=.4, C=complexity)
    p = [model(.2,x) for x in (4.,2.,3.)] + [model(.21,10.)]
    q = [model(.21,3.), model(.21,1.)]
    row, count, groups = a.matches({"p":p,"q":q})
    assert count == 4 and groups == 2
    assert row["C"] == pytest.approx((4/3 + 2)/2)


def test_drift_cannot_change_training_or_validation():
    base = c.simulation(37,"business",1)
    model = c.lightgbm(base["train"].X,base["train"].y,"bounded",33)
    a, scores = c.evaluate(model, base)
    path, restricted = c.evaluate(model, {k:base[k] for k in c.PERIODS})
    assert a == path and {k:scores[k] for k in c.PERIODS} == restricted
    assert all(v["excess"] >= 0. for v in scores.values())
