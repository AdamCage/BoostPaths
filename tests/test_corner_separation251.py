"""Verify the selection counterexample with inverse-logit constructions."""
from math import log,sqrt
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.special import betaincc

from boostpaths.corner_paths.vote import integrate
from research.corner251 import separation


@pytest.mark.parametrize("m",[64,65,128,256,1024,4096,65536])
def test_one_sided_tail(m):
    n = m*m
    t = sqrt(24*log(m)/m)/sqrt(2*n)
    p = 1/m
    row = separation.example(m)
    assert 0<t<=p and 0<row["ray"]<1 and 0<row["separation"]<1
    bound = separation.chernoff(n,p,t)
    assert 2*m*betaincc(m,n-m,p+t)<=bound<=2/m**2
    assert 1-bound-row["ray"]>=row["separation"]


def test_recover_winner_vector_on_smallest_design():
    m = 64
    n = m*m
    t = sqrt(24*log(m)/m)/sqrt(2*n)
    y = np.repeat([0,1],n)
    losses = np.full((2*n,m+1),2.+t+1/m)
    losses[:,0] = 2.
    losses[np.arange(2*n),1+np.arange(2*n)%m] -= 1.
    assert 1<losses.min() and losses.max()<3
    logits = (1-2*y[:,None])*np.log(np.expm1(losses))
    row = separation.example(m)
    vote = integrate(logits,y)
    assert_allclose(vote.weights,[row["ray"]]+[(1-row["ray"])/m]*m,rtol=0.,atol=2.e-10)
    assert vote.switches==2*n


def test_approaching_disjoint_support():
    a = separation.witnesses()
    assert a[-1]["separation"]>.96
    assert all(x["separation"]<y["separation"] for x,y in zip(a,a[1:]))
    with pytest.raises(ValueError):
        separation.example(63)

@pytest.mark.parametrize("n",[5,6,10,20,50,100,500,5000])
def test_three_models(n):
    size = 2*n
    y = np.repeat([0,1],n)
    losses = np.full((size,3),2.+.5/size**2)
    losses[:,0] = 2.
    losses[:2,1:] += [[-.5,.5],[.5,-.5]]
    logits = (1-2*y[:,None])*np.log(np.expm1(losses))
    row = separation.three(n)
    v = integrate(logits,y)
    assert v.switches==2
    assert_allclose(v.weights,[row["ray"]]+[(1-row["ray"])/2]*2,rtol=0.,atol=2.e-10)
    # Condition on s = (W1+W2)/n. The two weights split it uniformly.
    from scipy.integrate import quad
    r = 1/(size*n)
    d = (n-1)*(n-2)
    inside = quad(lambda s:d*s*(1-s)**(n-3),0,r)[0]
    rest = quad(lambda s:d*r*(1-s)**(n-3),r,1)[0]
    assert_allclose(inside+rest,row["dirichlet"],rtol=1.e-7,atol=1.e-12)
    assert row["separation"]>=row["bound"]
