"""Exact signed top-k certificate for one represented contribution matrix.

Use this on individual inputs when the complete ranking needs an exact check.
The small-panel study itself uses floating geometry plus a scalar check.
"""
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

from .dual import margin_radius, _ratio


@dataclass(frozen=True)
class Ranking:
    """A first failure and a list of dual bounds for unscreened contrasts.

    The first three fields are None precisely when no failure is attainable.
    critical=(i,j,eta) indexes the signed selected column and the outside
    column multiplied by eta. Each bound stores (i,j,eta,multiplier).
    """
    radius: Fraction | None
    weights: tuple | None
    critical: tuple | None
    bounds: tuple


def _integer(i):
    return not isinstance(i,bool) and isinstance(i,Integral)


def _problem(phi,base,m,k,slack):
    try:
        b = tuple(map(_ratio,base))
        rows = [tuple(map(_ratio,r)) for r in phi]
        eps = _ratio(slack)
    except (TypeError,OverflowError,ZeroDivisionError) as err:
        raise ValueError("Expected finite contributions and reference scores") from err
    if (not _integer(m) or not 1<=m<len(b) or len(rows)!=len(b) or eps<0
            or not _integer(k) or not 1<=k<len(rows[0])):
        raise ValueError("Require 0 < m < n, 0 < k < d, matched rows and nonnegative slack")
    m,k = int(m),int(k)
    cols = list(zip(*rows,strict=True))
    means = [sum(v[:m])/m for v in cols]
    order = sorted(range(len(cols)),key=lambda j:-abs(means[j]))
    # Calibration makes subtracting any multiple of b cost-free. Use two
    # directions per field and the better of the raw and secant bounds.
    lo,hi = min(range(len(b)),key=b.__getitem__),max(range(len(b)),key=b.__getitem__)
    rates = {}
    for j,col in enumerate(cols):
        slope = (col[hi]-col[lo])/(b[hi]-b[lo]) if b[hi]!=b[lo] else 0
        residual = [x-slope*y for x,y in zip(col,b)]
        for s in (-1,1):
            rates[j,s] = min(max(s*x for x in z[:m])-min(s*x for x in z[m:])
                             for z in (col,residual))
    pairs = {}
    for i in order[:k]:
        sign = 1 if means[i]>=0 else -1
        for j in order[k:]:
            for eta in (-1,1):
                gap = abs(means[i])-eta*means[j]-eps
                loss = max(Fraction(0),rates[i,sign]+rates[j,-eta])
                pairs[i,j,eta] = sign,gap,loss
    return b,cols,m,eps,pairs


def _column(cols,eps,idx,sign):
    i,j,eta = idx
    return tuple(sign*x-eta*y-eps for x,y in zip(cols[i],cols[j],strict=True))


def _limit(n,m,radius):
    return Fraction(min(m,n-m),m) if radius is None else radius


def signed_radius(phi,base,m,*,k=3,slack=0,seed=0):
    """Minimum TV to lose strict signed membership, at fixed mean baseline.

    Rows of phi are references, columns are features or groups. Initial
    weights are uniform on the first m rows. Floats denote exact dyadics.
    Worst-case expected O(nd + p log p + pn log² n) arithmetic operations
    for p=2k(d-k). Randomness can change multipliers but not the radius.
    """
    b,cols,m,eps,pairs = _problem(phi,base,m,k,slack)
    limit = _limit(len(b),m,None)
    jobs = []
    for idx,(_,gap,rate) in pairs.items():
        if gap<=0:
            initial = tuple(Fraction(int(i<m),m) for i in range(len(b)))
            return Ranking(Fraction(0),initial,idx,())
        if gap<=limit*rate:
            jobs.append((gap/rate,idx))
    bounds = []
    hit = radius = weights = None
    for lower,idx in sorted(jobs):
        if radius is not None and lower>radius:
            break
        h = _column(cols,eps,idx,pairs[idx][0])
        proof = margin_radius(h,b,m,seed=seed)
        bounds.append((*idx,proof.multiplier))
        if proof.radius is not None and (radius is None or proof.radius<radius):
            radius,weights,hit = proof.radius,proof.weights,idx
    return Ranking(radius,weights,hit,tuple(bounds))


def _lower(h,b,m,lam,radius):
    """Check a multiplier by one sort, without searching for a crossing."""
    center = sum(b[:m])/m
    w = [v+lam*(u-center) for v,u in zip(h,b,strict=True)]
    left = sum(w[:m])/m
    if left<=0:
        return False
    for step,(x,y) in enumerate(zip(sorted(w[:m],reverse=True),sorted(w[m:]))):
        if x<=y:
            break
        gain = x-y
        if left<=gain/m:
            return radius is not None and Fraction(step,m)+left/gain>=radius
        left -= gain/m
    return True


def verify_ranking(result,phi,base,m,*,k=3,slack=0):
    """Check an attaining witness and every lower bound without pivot searches."""
    b,cols,m,eps,pairs = _problem(phi,base,m,k,slack)
    if not isinstance(result,Ranking) or not isinstance(result.bounds,tuple):
        raise ValueError("Missing certificate")
    r,q,key = result.radius,result.weights,result.critical
    limit = _limit(len(b),m,r)
    if r is None:
        if q is not None or key is not None:
            raise ValueError("Infeasibility and witness conflict")
    else:
        if (not isinstance(r,Fraction) or r<0 or r>_limit(len(b),m,None)
                or not isinstance(q,tuple) or len(q)!=len(b)
                or not all(isinstance(x,Fraction) and 0<=x<=Fraction(1,m) for x in q)
                or sum(q)!=1 or sum(q[m:])!=r
                or sum(x*y for x,y in zip(q,b))!=sum(b[:m])/m
                or not isinstance(key,tuple) or not all(map(_integer,key)) or key not in pairs):
            raise ValueError("Invalid calibrated weight vector or contrast")
        gap = _column(cols,eps,key,pairs[key][0])
        if sum(x*y for x,y in zip(q,gap))>0:
            raise ValueError("The reported contrast does not fail")
        if not r:
            if result.bounds:
                raise ValueError("Unexpected bounds for an initial tie")
            return True

    seen = set()
    for entry in result.bounds:
        if not isinstance(entry,tuple) or len(entry)!=4:
            raise ValueError("Invalid multiplier record")
        idx,lam = entry[:3],entry[3]
        if (not all(map(_integer,idx)) or idx not in pairs or idx in seen
                or not isinstance(lam,Fraction)):
            raise ValueError("Unknown or duplicate contrast")
        h = _column(cols,eps,idx,pairs[idx][0])
        if not _lower(h,b,m,lam,r):
            raise ValueError("Multiplier fails to establish the lower bound")
        seen.add(idx)
    for idx,(_,gap,rate) in pairs.items():
        if idx not in seen and gap<=limit*rate:
            raise ValueError("Unverified competitor")
    return True
