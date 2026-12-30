"""Sharp initial sensitivity with one fixed background mean.

A size-m initial panel is uniform. At most 1/m mass may be reallocated here.
For larger perturbations, use dual.margin_radius for the first failure.
"""
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

from .dual import _ratio


@dataclass(frozen=True)
class Transfer:
    """A positive rate is attained by transferring t times each listed mass."""
    rate: Fraction
    panel: tuple
    outgoing: tuple       # (reference index, normalized mass)
    incoming: tuple


def _upper(ids,b,h,sign):
    """Upper hull of (b, sign*h). At equal b retain just the highest point."""
    by_value = {}
    for i in ids:
        if b[i] not in by_value or sign*h[i]>sign*h[by_value[b[i]]]:
            by_value[b[i]] = i
    hull = []
    for value,k in sorted(by_value.items()):
        while len(hull)>1:
            i,j = hull[-2:]
            cross = (b[j]-b[i])*(h[k]-h[j])-(b[k]-b[j])*(h[j]-h[i])
            if sign*cross<0:
                break
            hull.pop()
        hull.append(k)
    return [b[i] for i in hull],hull


def _point(hull,t,h):
    knots,ids = hull
    j = bisect_left(knots,t)
    if knots[j]==t:
        return h[ids[j]],((ids[j],Fraction(1)),)
    w = (t-knots[j-1])/(knots[j]-knots[j-1])
    i,k = ids[j-1],ids[j]
    return (1-w)*h[i]+w*h[k],((i,1-w),(k,w))


def initial_rate(h,base,m,*,any_panel=False):
    """Maximal decrease of the weighted margin per unit of TV up to 1/m.

    With any_panel=False, the first m rows form the initial panel and the
    remaining rows are reserves. With any_panel=True, optimize over all
    panels of size m, assuming at least two donors and two reserves.
    The returned panel and the two distributions give a sharp witness.
    Runtime O(n log n) in the arithmetic model, including all tie cases.
    """
    h,b = tuple(map(_ratio,h)),tuple(map(_ratio,base))
    n = len(b)
    if isinstance(m,bool) or not isinstance(m,Integral) or len(h)!=n or not 1<=m<n:
        raise ValueError("Expected paired scores and 0 < m < number of rows")
    m = int(m)
    if any_panel and not 2<=m<=n-2:
        raise ValueError("Optimizing across panels requires two donors and two reserves")
    upper = _upper(range(n if any_panel else m),b,h,1)
    lower = _upper(range(0 if any_panel else m,n),b,h,-1)
    left,right = max(upper[0][0],lower[0][0]),min(upper[0][-1],lower[0][-1])
    rate,outgoing,incoming = Fraction(0),(),()
    for t in upper[0]+lower[0]:
        if not left<=t<=right:
            continue
        a,source = _point(upper,t,h)
        c,dest = _point(lower,t,h)
        if a-c>rate:
            rate,outgoing,incoming = a-c,source,dest
    panel = tuple(range(m))
    if any_panel and rate:
        donors = {i for i,_ in outgoing}
        reserve = {i for i,_ in incoming}
        if donors & reserve:
            raise ArithmeticError("Overlapping hull witnesses")
        other = [i for i in range(n) if i not in donors and i not in reserve]
        panel = tuple(sorted(donors.union(other[:m-len(donors)])))
    return Transfer(rate,panel,outgoing,incoming)
