"""Direct checks on the active, uniform and near-uniform regimes."""
import math
from itertools import product

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import softmax

from research.paired242.asymptotic import design
from research.paired242.boundary import boundary, verify
from research.paired242.continuum import solve


@pytest.mark.parametrize("p",[2,3])
def test_known_continuous_optima(p):
    data = design(p)
    sol = solve(data.logits,data.labels,data.slack)
    np.testing.assert_allclose(sol.weights,data.weights,atol=2.e-10,rtol=0.)
    assert abs(sol.multiplier-2.) < 1.e-9
    assert sol.loss<=sol.ceiling
    assert sol.entropy<=sol.upper<=sol.entropy+2.e-11
    assert sol.tv_bound<3.e-6


@pytest.mark.parametrize("p",[1,6,16,128])
def test_solve_without_tuple_enumeration(p):
    rng = np.random.default_rng(19)
    y = rng.integers(2,size=700)
    z = (2*y-1)[:,None]*np.linspace(1.,-.7,p)[None,:]+.78*rng.normal(size=(len(y),p))
    s = solve(z,y,.0005)
    assert s.loss<=s.ceiling and s.upper>=s.entropy and s.tv_bound<3.e-6
    v = z@s.weights
    loss = np.logaddexp(0.,v*(1.-2.*y)).mean()
    assert abs(loss-s.loss)<1.e-13
    grad = ((1./(1.+np.exp(-v))-y)@z)/len(y)
    np.testing.assert_allclose(s.weights,softmax(-s.multiplier*grad),atol=1.e-9,rtol=0.)
    if p>1:
        assert abs(s.loss-s.ceiling)<1.e-10
    else:
        assert s.steps==0 and s.weights[0]==1.


@pytest.mark.parametrize("k,alpha",product([2,4,8],[-.5,0.,.25,.5,1.]))
def test_boundary_against_ordered_enumeration(k,alpha):
    scores = np.array(list(product([-2.,2.],repeat=k)))
    v = np.logaddexp(0.,scores.mean(axis=1))-math.log(2.)-alpha/k
    t = brentq(lambda x: softmax(-x*v)@v,0.,500.) if v.mean()>0. else 0.
    q = softmax(-t*v)
    w = q@(scores<0).mean(axis=1)
    deficit = k*(k*math.log(2.)+q@np.log(q))
    np.testing.assert_allclose(boundary(k,alpha),[t,k*(w-.5),deficit],atol=1.e-10,rtol=0.)


def test_tiny_multiplicities_and_limits():
    assert len(verify())==25
    t,d,h = boundary(1200,-679.3430034203674)
    assert 21000.<t<22000. and 599.<d<600. and 0.<h<1200**2*math.log(2.)
    with pytest.raises(ValueError):
        boundary(4,-4.)


@pytest.mark.parametrize("s",[True,0.,-1.,float("nan"),1.e-30])
def test_invalid_ceiling(s):
    with pytest.raises(ValueError):
        solve([[1.,-2.]],[0],s)
