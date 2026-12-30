"""Exact finite-state checks of the population statements in research/seal201/gain.md."""
from fractions import Fraction as Q
from itertools import product
import pytest


def expectation(weights, values):
    return sum(a*b for a,b in zip(weights,values,strict=True))


def moments(p,g,h,s):
    H = expectation(p,h)
    T = sum(w*b*x for w,b,x in zip(p,h,s,strict=True))
    A = sum(w*a*x for w,a,x in zip(p,g,s,strict=True))-expectation(p,g)*T/H
    return A,T,H


def score(m,ridge):
    a,t,h = m
    return a*a/(h+ridge-t*t/h)


@pytest.mark.parametrize("ridge",[Q(1,1000),Q(1),Q(100)])
def test_oriented_gap_all_small_joint_tables(ridge):
    # All joint laws of binary (t,s) whose integer cell counts are in 0..4.
    t,s = (1,1,-1,-1),(1,-1,1,-1)
    h = (Q(1,4),Q(1,6),Q(1,5),Q(1,7))
    g = [y*(Q(2,7)-Q(3,5)*x) for y,x in zip(h,t,strict=True)]
    seen = 0
    for counts in product(range(5),repeat=4):
        if not sum(counts[:2]) or not sum(counts[2:]):
            continue
        p = [Q(n,sum(counts)) for n in counts]
        a,b,c,d = [w*y for w,y in zip(p,h,strict=True)]
        errors = b/(a+b)+c/(c+d)
        oriented = min(errors,2-errors)
        relative = score(moments(p,g,h,s),ridge)/score(moments(p,g,h,t),ridge)
        assert 0<=relative<=1-oriented
        assert (relative==1)==(oriented==0)
        seen += 1
    assert seen==576


def test_convexity_along_interval_with_constant_conditional_moments():
    # A and T are affine within each interval. Cells have different curvatures.
    h = (Q(1,5),Q(1,6),Q(1,7),Q(1,8))
    g = (Q(-1,4),Q(1,4),Q(1,3),Q(1,7))
    p = (Q(1,5),Q(1,5),Q(1,5),Q(2,5))
    edges = [moments(p,g,h,s) for s in [(1,-1,1,-1),(-1,1,1,-1),(-1,1,-1,1)]]
    for lo,hi in zip(edges,edges[1:]):
        for n in range(17):
            t = Q(n,16)
            mid = tuple((1-t)*a+t*b for a,b in zip(lo,hi,strict=True))
            assert score(mid,Q(1,17))<=(1-t)*score(lo,Q(1,17))+t*score(hi,Q(1,17))


def test_balanced_other_factor_does_not_imply_cut_recovery():
    # R has zero conditional mean. The R main effect overwhelms the product.
    p = h = (Q(1,4),)*4
    g = (Q(1,10),Q(-1,10),Q(3,10),Q(-3,10))
    endpoint,cut = (1,-1,1,-1),(-1,1,1,-1)
    assert score(moments(p,g,h,endpoint),Q(1))==4*score(moments(p,g,h,cut),Q(1))


@pytest.mark.parametrize("d",[1,2,3,4])
def test_one_sweep_all_orders_and_screening(d):
    from itertools import permutations
    from math import prod
    q = [Q(1,8),Q(4,5),Q(2,7),Q(5,9)][:d]
    cuts = sorted({Q(),*q,Q(1,2),Q(1,3),Q(3,4),Q(1)})
    a,b,H = Q(1,12),Q(-1,4),Q(1,4)

    def gain(u):
        es = prod(1-2*v for v in u)
        et = prod(1-2*v for v in q)
        est = prod(1-2*abs(v-w) for v,w in zip(u,q,strict=True))
        return score((a*es+b*est-(a+b*et)*es,H*es,H),Q(1,50))

    for visit in permutations(range(d)):
        start = [Q(1,2)]*d
        assert gain(start)>0
        for j in visit:
            values = [gain(start[:j]+[x]+start[j+1:]) for x in cuts]
            assert values.count(max(values))==1
            start[j] = cuts[values.index(max(values))]
            assert start[j]==q[j]
        assert start==q
    # Appending an independent median cut without removing an existing column
    # forces E[s] and E[st] to zero. This also holds if a signal column is omitted.
    assert score((Q(0),Q(0),H),Q(1,50))==0
