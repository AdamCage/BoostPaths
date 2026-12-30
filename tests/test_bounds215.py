"""Numerical checks of the inequalities in the fixed, balanced design."""
from itertools import product
from math import comb, exp, log, log1p, sqrt

import pytest


@pytest.mark.parametrize("m,limits", [
    (2, (.11919,.14131,.68805,.69081)),
    (8, (.02258,.10210,.67597,.68590)),
    (32,(.00596,.03988,.67390,.67812)),
])
def test_full_table_separation(m,limits):
    j,r,d,s,a,ridge = 64,4,3,.4,.5,4.
    h = m/4.
    total = j*h
    w = 1.-s*s/4.
    k = lambda u:a*u/(ridge+a*u)
    c = a*a/(2.*(ridge+a*total))
    det = d/2.*log1p(a*total/ridge)
    mu = total*sqrt(r*s*s)
    rejection = .5*exp(det/2.-c*mu*mu/(2.+2.*c*total))
    upper = s*s*((1.-k(total))**2+rejection)+w/(r*total)*(4*d*k(total)**2+k(r*total)**2)
    signed = k(h)*sqrt(s*s+w/(r*total))
    assert signed<s<log(1.5)
    lower = (s-signed)**2
    ll_c = log(2.)+(upper-s*s)/8.
    ll_i = log1p(exp(signed))-(.5+s/4.)*signed
    assert upper<=limits[0]<limits[1]<=lower
    assert ll_c<=limits[2]<limits[3]<=ll_i
    assert max(abs(u-v) for u,v in zip((upper,lower,ll_c,ll_i),limits))<1.e-5


@pytest.mark.parametrize("s", [.0,.4,.8])
@pytest.mark.parametrize("m", [2,8])
def test_projected_moment_and_sign_reversal(s,m):
    r,d,a,ridge = 4,3,.5,4.
    h = m/4.
    prob = [.5-s/4.]*2+[.5+s/4.]*2
    mass = [[comb(m,n)*p**n*(1.-p)**(m-n) for n in range(m+1)] for p in prob]
    expectation = 0.
    for outcomes in product(range(m+1),repeat=r):
        weight = 1.
        for i,k in enumerate(outcomes):
            weight *= mass[i][k]
        center = sum(outcomes)/r
        expectation += weight*sum((k-center)**2 for k in outcomes)
    x = s*s*r
    var = h*(d-d*x/(4*r))
    assert expectation==pytest.approx(h*h*x+var,abs=1.e-10)
    rate = .5*(a*a*expectation/(ridge+a*h)-d*log1p(a*h/ridge))
    if s<=.4:
        assert rate<0.
    if s==.8 and m==8:
        assert rate>0.
        k = a*h/(ridge+a*h)
        assert ((1.-k)**2*x+k*k*var/(h*h))/r<s*s
