"""Sharpness for one turnover slot, fixed and optimized original panels."""
from fractions import Fraction as F
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
import pytest

from boostpaths.horizon_paths.window import initial_rate


def _direct(h,b,m):
    r = linprog(h,A_ub=[[0]*m+[1]*(len(h)-m)],b_ub=[1/m],
                A_eq=[np.ones(len(h)),b],b_eq=[1,sum(b[:m])/m],
                bounds=(0,1/m),method="highs")
    assert r.success
    return sum(h[:m])-m*r.fun


def _chebyshev(h,b):
    v = np.stack((np.ones(len(b)),b),axis=1)
    a = np.column_stack((np.vstack((v,-v)),-np.ones(2*len(b))))
    p = linprog([0.,0.,1.],A_ub=a,b_ub=np.r_[h,-np.asarray(h)],bounds=(None,None))
    assert p.success
    return p.fun


def _witness(transfer,h,b,m):
    q = [F(int(i in transfer.panel),m) for i in range(len(h))]
    assert len(transfer.panel)==m
    p = q.copy()
    assert len(transfer.outgoing)+len(transfer.incoming)<=3
    for i,t in transfer.outgoing:
        assert i in transfer.panel
        q[i] -= t/m
    for i,t in transfer.incoming:
        assert i not in transfer.panel
        q[i] += t/m
    assert min(q)>=0 and max(q)<=F(1,m) and sum(q)==1
    assert sum((u-v)*w for u,v,w in zip(p,q,h,strict=True))*m==transfer.rate
    assert sum((u-v)*w for u,v,w in zip(p,q,b,strict=True))==0


@pytest.mark.parametrize("m",[2,3,4,5])
def test_maximum_over_all_panels(m):
    n = 7
    rng = np.random.default_rng(m)
    for k in range(9):
        h = rng.integers(-9,10,n).tolist()
        b = rng.integers(-2,3,n).tolist() if k else [3]*n
        rate = initial_rate(h,b,m,any_panel=True)
        _witness(rate,h,b,m)
        assert float(rate.rate)==pytest.approx(2*_chebyshev(h,b),abs=1.e-9)
        best = F(0)
        for group in combinations(range(n),m):
            order = list(group)+sorted(set(range(n))-set(group))
            v = initial_rate([h[i] for i in order],[b[i] for i in order],m)
            best = max(best,v.rate)
        assert best==rate.rate
        fixed = initial_rate(h,b,m)
        assert float(fixed.rate)==pytest.approx(_direct(h,b,m),abs=1.e-9)
        _witness(fixed,h,b,m)


def test_affine_invariance_and_sharp_size_requirement():
    b = [-2,1,7,1,1]
    h = [12+3*v for v in b]
    assert initial_rate(h,b,3,any_panel=True).rate==0
    assert initial_rate([1,1,0,0],[-1,1,0,0],2).rate==1
    for h,b in [([1,1,0],[-1,1,0]),([0,1,1],[0,-1,1])]:
        assert initial_rate(h,b,1).rate==0
        with pytest.raises(ValueError):
            initial_rate(h,b,1,any_panel=True)


@pytest.mark.parametrize("d",[2,3,8])
def test_sharp_signed_pair_constants(d):
    b = [0,0,-1,2]
    u = [1,1,-3,-3]
    for factors,ratio in (([1]+[F(-1,d-1)]*(d-1),F(d,d-1)),([1,-1]+[0]*(d-2),F(2))):
        cols = [[a*v+F(10-s,d) for v,s in zip(u,b)] for a in factors]
        assert [sum(col[i] for col in cols) for i in range(4)]==[10-s for s in b]
        rate = lambda h:initial_rate(h,b,2,any_panel=True).rate
        peak = max(map(rate,cols))
        pair = max(rate([x+sign*y for x,y in zip(c,e)]) for c,e in combinations(cols,2)
                   for sign in (-1,1))
        assert pair==peak*ratio and peak>0
