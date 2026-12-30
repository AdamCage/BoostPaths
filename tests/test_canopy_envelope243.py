"""Direct subset checks and independent challenges to the dispersion bounds."""
from itertools import product
from math import fsum, sqrt

import numpy as np
import pytest

from research.canopy243.envelope import evaluate, extremal, sharp


@pytest.mark.parametrize("centered", [True,False])
@pytest.mark.parametrize("rho", [0.,1.e-6,.05,1.,2.])
def test_arbitrary_order_ridge_and_absolute_budget(centered,rho):
    rng = np.random.default_rng(413)
    for k in range(3,10):
        for _ in range(10):
            mass = rng.dirichlet(np.full(k,1.7))
            p = mass.tolist()
            values = np.sort(rng.normal(size=k))
            scale = np.sqrt((1.+rho)*rho)
            if centered:
                values -= mass@values
            else:
                values += 3.*scale
            mu,energy,best = evaluate(p,values,rho)
            cap = max(best,mu**2/(1.+rho))
            fixed,y = extremal(p,rho,mu,cap)
            assert energy<=fixed+1.e-9
            assert np.all(np.diff(y)>=-1.e-9)
            np.testing.assert_allclose(evaluate(p,y,rho),(mu,fixed,cap),rtol=1.e-9,atol=2.e-10)
            current = cap-mu*mu/(1+2*rho)
            assert fixed<=current*sharp(k,min(p),rho,centered)[0]+1.e-8
            # Theorem 4, valid even when the mean is arbitrary.
            assert fixed<=cap*sharp(k,min(p),rho,True)[0]+1.e-8


def test_two_cells_can_break_absolute_centered_bound():
    rho,p = .1,[.1,.9]
    c,_,_ = sharp(2,.1,rho,True)
    absolute,means = extremal(p,rho,-.15,1.)
    assert absolute>c
    assert evaluate(p,means,rho)[2]==pytest.approx(1.)


def test_tied_node_can_hide_dispersion():
    for k,a,r in product(range(2,9),(.01,.05,.1),(.001,.1,10.)):
        c,p,y = sharp(k,a,r)
        mu,e,q = evaluate(p,y,r)
        assert e==pytest.approx(c)
        assert q==pytest.approx(mu**2/(1+r))
        assert p[-1]==pytest.approx(a)
        assert fsum(p)==pytest.approx(1.)
        assert min(p)>=a-2.e-12
        assert e>0


def test_unregularized_examples():
    np.testing.assert_allclose(sharp(4,.25)[0],5-2*sqrt(3))
    np.testing.assert_allclose(sharp(4,.10)[0],2.)
    np.testing.assert_allclose(sharp(4,.10)[1],[.1,.4,.4,.1])
    assert extremal([.4,.6],0.,-.5,.25)==(0.,[-.5,-.5])


@pytest.mark.parametrize("args",[(1,.1),(5,.21),(3,.1,-1.),(4,.05,float("nan"))])
def test_invalid_sharp(args):
    with pytest.raises(ValueError):
        sharp(*args)


def test_invalid_order():
    with pytest.raises(ValueError):
        extremal([.5,.4],0.,0.,1.)
    with pytest.raises(ValueError):
        extremal([.5,.5],.1,1.,.1)


def test_unresolved_grid_is_rejected():
    with pytest.raises(ArithmeticError,match="precision"):
        sharp(4,1.e-20)
