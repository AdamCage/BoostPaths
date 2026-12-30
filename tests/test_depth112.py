"""Independent exact risk and score decomposition on the uniform sign cube."""
import numpy as np
import pytest

from research.depth112 import run


@pytest.mark.parametrize("u", run.U)
def test_oracle_and_constrained_minimum(u):
    x,y,test,p,cols,a,b = run.design(run.SEEDS[0],u)
    np.testing.assert_array_equal(x.sum(axis=0),0.)
    assert len(np.unique(test,axis=0)) == 4096
    restricted = .5+u*a
    full = .5+u*a+(.4-u)*a*b
    np.testing.assert_allclose(full,p)
    for prob, minimum in [(restricted,run.entropy(.5+u)),(p,run.entropy(p).mean())]:
        f = np.log(prob/(1-prob))
        assert np.isclose(np.mean(np.logaddexp(0.,f)-p*f),minimum)
    # Conditional mean of AB vanishes when any one of the eight bits is omitted.
    for j in cols:
        values = (a*b).reshape(-1,2,1<<j)
        np.testing.assert_allclose(values.mean(axis=1),0.)
    assert run.entropy(.5+u) > run.entropy(p).mean()


def test_depth_two_learns_an_eighth_order_logit():
    r = run.fit((run.SEEDS[0],.2,"all"))
    assert r["risk"] < r["bound"]
    assert r["complete_paths"] > 0
    assert r["walsh"] > 0.
    assert r["error"] < 1e-12
