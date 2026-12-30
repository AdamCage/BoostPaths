"""Direct integration of both extremizers for arbitrary branch cut sets."""
from itertools import product

import numpy as np
import pytest

from research.hinge241.bounds import interaction_bounds


def integrate(result, pi, scores):
    grid = np.union1d(result.left,result.right)
    weights = np.diff(grid)
    mid = (grid[1:]+grid[:-1])*.5
    rows = np.array([np.asarray(row)[np.searchsorted(cuts,mid)-1]
                     for row,cuts in zip(scores,(result.left,result.right),strict=True)])
    masses = np.array([1-pi,pi])
    centered = rows - (rows@weights)[:,None]
    t = masses@(centered**2)@weights
    j = masses@((centered-masses@centered)**2)@weights
    return j,t


@pytest.mark.parametrize("pi",[.05,.25,.5,.75,.98])
def test_spectral_bounds_are_attained(pi):
    rng = np.random.default_rng(42)
    for m,n in product([1,2,7],[1,3,6]):
        p,q = (rng.uniform(.02,.98,k) for k in (m,n))
        result = interaction_bounds(pi,p,q)
        for coeff,values in ((result.lower,result.minimum),(result.upper,result.maximum)):
            j,t = integrate(result,pi,values)
            assert t==pytest.approx(1.,abs=2.e-12)
            assert j==pytest.approx(coeff,abs=2.e-12)
        for _ in range(10):
            j,t = integrate(result,pi,(rng.normal(size=m+1),rng.normal(size=n+1)))
            assert result.lower*t-1.e-12 <= j <= result.upper*t+1.e-12


def test_separated_interlaced_and_shared_knots():
    x,y = [.07,.1,.15],[.4,.8,.9]
    a = interaction_bounds(.5,x,y)
    assert a.correlation==pytest.approx(np.sqrt(.15*.6/(.4*.85)))
    b = interaction_bounds(.5,[.1,.4,.8],[.2,.6,.9])
    assert 0. < b.lower < b.upper < 1.
    for p,q in [([.2,.7],[.7,.1]),([.1,.4,.9],[.9,.4,.1,.1])]:
        z = interaction_bounds(.4,p,q)
        assert z.lower==0 and z.upper==1
        for expected,rows in enumerate((z.minimum,z.maximum)):
            j,t = integrate(z,.4,rows)
            assert t==pytest.approx(1.,abs=1.e-13)
            assert j==pytest.approx(expected,abs=1.e-13)


def test_opening_example_and_reference_denominators():
    z = interaction_bounds(.5,[2/3],[1/3])
    assert z.lower==pytest.approx(1/4)
    assert z.upper==pytest.approx(3/4)
    assert z.sensitivity(1)==pytest.approx((1/14,1/7))
    assert z.sensitivity(4)==pytest.approx((5/67,7/67))
    assert z.sensitivity()==pytest.approx((1/13,1/13))
    for k in (True,0,-1,1.2):
        with pytest.raises(ValueError):
            z.sensitivity(k)


@pytest.mark.parametrize("pi,left,right",[(0,[.4],[.2]),(1,[.4],[.2]),(.2,[],[.8]),
                         (.3,[.5],[1.]),(.8,[float("nan")],[.5]),(.8,[.8],[[.5]])])
def test_invalid_probabilities(pi,left,right):
    with pytest.raises(ValueError):
        interaction_bounds(pi,left,right)


@pytest.mark.parametrize("p,q", [([1.e-40],[.25]), ([.7],[1.e-85]),
                                 ([1.e-60,1.e-45],[.5,.7]),
                                 ([1.e-80,.8],[1.e-40,.2])])
def test_rare_cuts_preserve_centered_unit_witnesses(p,q):
    z = interaction_bounds(.5,p,q)
    if max(p)<min(q) or max(q)<min(p):
        a,b = (max(p),min(q)) if max(p)<min(q) else (max(q),min(p))
        expected = np.sqrt((a/b)*((1.-b)/(1.-a)))
        assert z.correlation==pytest.approx(expected,rel=1.e-12,abs=0.)
    for coeff,rows in ((z.lower,z.minimum),(z.upper,z.maximum)):
        for grid,row in zip((z.left,z.right),rows,strict=True):
            assert np.diff(grid)@row==pytest.approx(0.,abs=1.e-13)
        j,t = integrate(z,.5,rows)
        assert t==pytest.approx(1.,abs=1.e-13)
        assert j==pytest.approx(coeff,abs=1.e-13)


def test_adjacent_float_probabilities_have_positive_lower_bound():
    a = .5
    b = np.nextafter(a,1.)
    z = interaction_bounds(.5,[a],[b])
    assert z.lower==pytest.approx((b-a)/(4*b*(1-a)),rel=1.e-12,abs=0.)
