"""Exact calibrated TV radius of one linear margin, using rational arithmetic.

No enumeration of reference subsets or pairwise slopes. Random pivots affect
only the running time. Inputs that are binary floats denote exact dyadics.
"""
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral
from random import Random


@dataclass(frozen=True)
class Certificate:
    radius: Fraction | None       # None means infeasible even with all mass moved
    multiplier: Fraction
    weights: tuple | None         # a minimizing calibrated measure, if finite
    probes: int


def _inversion(left,right,rng):
    """Sample a line pair uniformly among inversions of two permutations."""
    rank = {key:i for i,key in enumerate(right)}
    a = left.copy()
    b = [0]*len(a)
    count,pick = 0,None
    step = 1
    while step<len(a):
        for start in range(0,len(a),2*step):
            mid = min(start+step,len(a))
            end = min(start+2*step,len(a))
            i,j = start,mid
            for k in range(start,end):
                if i<mid and (j==end or rank[a[i]]<rank[a[j]]):
                    b[k] = a[i]
                    i += 1
                else:
                    if i<mid:
                        # All unread lines of the left run invert with a[j].
                        count += mid-i
                        u = rng.randrange(count)
                        if u<mid-i:
                            pick = a[i+u],a[j]
                    b[k] = a[j]
                    j += 1
        a,b = b,a
        step *= 2
    return pick


def _order(h,b,limit,side):
    """At L+ use side=1, at R- use -1. Parallel ties keep row order."""
    if limit is None:
        return sorted(range(len(h)),key=lambda i:(-side*b[i],h[i],i))
    return sorted(range(len(h)),key=lambda i:(h[i]+limit*b[i],side*b[i],i))


def _extreme(scores,b,m,target,orientation):
    # Work in units of one original row (1/m). Remove the largest shifted
    # margins and add the smallest. Order ties by baseline, not row index.
    donors = sorted(range(m),key=lambda i:(-scores[i],-orientation*b[i]))
    receivers = sorted(range(m,len(b)),key=lambda i:(scores[i],orientation*b[i]))
    q = [Fraction(int(i<m),m) for i in range(len(b))]
    left = target
    for i,j in zip(donors,receivers):
        gain = scores[i]-scores[j]
        if gain<=0:
            break
        amount = min(left/gain,Fraction(1,m))
        q[i] -= amount
        q[j] += amount
        left -= amount*gain
        if not left:
            return tuple(q)
    return None


def _ratio(x):
    if isinstance(x,Integral):
        return Fraction(int(x))
    if hasattr(x,"as_integer_ratio"):
        return Fraction(*x.as_integer_ratio())
    return Fraction(x)


def margin_radius(h,base,m,*,seed=0):
    """First distance to q.h <= 0 with q.base fixed and max(q) <= 1/m.

    p is uniform on the first m of n rows. Returns the radius, an attaining
    witness, a dual multiplier and the number of probes. A null radius field
    denotes infinity. Expected O(n log² n) ordered field operations.
    """
    h = tuple(map(_ratio,h))
    b = tuple(map(_ratio,base))
    n = len(b)
    if len(h)!=n or isinstance(m,bool) or not isinstance(m,Integral) or not 1<=m<n:
        raise ValueError("Expected paired scores and 0 < m < number of rows")
    m = int(m)
    center = sum(b[:m])/m
    target = sum(h[:m])/m
    if target<=0:
        q = tuple(Fraction(int(i<m),m) for i in range(n))
        return Certificate(Fraction(0),Fraction(0),q,0)
    rng = Random(seed)
    left,right,lam,probes = None,None,Fraction(0),0
    while True:
        probes += 1
        z = [v+lam*(u-center) for v,u in zip(h,b,strict=True)]
        low = _extreme(z,b,m,target,1)
        if low is None:
            return Certificate(None,lam,None,probes)
        high = _extreme(z,b,m,target,-1)
        a,c = [sum(w*y for w,y in zip(q,b,strict=True))-center for q in (low,high)]
        if a<=0<=c:
            t = -a/(c-a) if a<c else Fraction(0)
            q = tuple((1-t)*u+t*v for u,v in zip(low,high,strict=True))
            return Certificate(sum(q[m:]),lam,q,probes)
        if a>0:
            left = lam
        else:
            right = lam
        pair = _inversion(_order(h,b,left,1),_order(h,b,right,-1),rng)
        if pair is None:
            raise ArithmeticError("No crossing in the open search interval")
        i,j = pair
        lam = (h[i]-h[j])/(b[j]-b[i])
