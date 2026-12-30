from fractions import Fraction as F
from itertools import product
from math import comb, exp

import numpy as np
import pytest

from boostpaths.joint import _four, _pack
from research.coverage125 import run as cert


def test_transfer_constant_and_imbalance():
    for n in range(4,12,2):
        for s in range(1,n+1):
            masses = [F(comb(n-s,n//2-k),comb(n,n//2)) if 0<=n//2-k<=n-s else F(0)
                      for k in range(s+1)]
            assert sum(comb(s,k)*mass for k,mass in enumerate(masses))==1
            assert max(masses)*2**s==cert.ratio(n,s)
            d = F(1,3)
            count = sum(abs(sum(row))>d*s for row in product((-1,1), repeat=s))
            assert cert.imbalance(s,d)==F(count,1<<s)


def test_packed_four_score_equals_contrast():
    rng = np.random.default_rng(42)
    for n in (71,384,2867):
        x = rng.random((4,n))>.5
        y = rng.random(n)<.4
        _,score = _four(_pack(x),_pack(y[None])[0],n)
        sign = np.prod(2*x.astype(int)-1,axis=0)
        t = (sign-sign.mean())@(2*y.astype(int)-1)/np.linalg.norm(sign-sign.mean())
        assert score==pytest.approx(t*t/(4*n))


@pytest.mark.parametrize("p",[F(29,50),F(7,10)])
def test_two_cell_bound_including_ties(p):
    for k,l in [(1,3),(4,2),(4,5)]:
        for t in (F(0),F(1),F(3,2),F(4)):
            actual = 0
            for matches in product((False,True),repeat=k+l):
                total = sum(matches)
                a = F(sum(matches[:k]),k)+F(sum(matches[k:]),l)-1
                if a<=0 or 4*k*l*a*a<=(k+l)*t*t:
                    actual += p**total*(1-p)**(k+l-total)
            upper = cert.first_tail(k,l,p,t)
            assert actual <= upper <= actual + F(1,10**24)


def test_monotone_arithmetic():
    for number in (F(0),F(1,3),F(20),F(60),F(150)):
        value = cert.exp_minus(number)
        assert exp(-float(number))<=float(value)<=exp(-float(number))+2e-15
    with pytest.raises(ValueError):
        cert.ratio(5,2)
    assert cert.bound(100,F(0))["lower"]=="0.000000000000000"
