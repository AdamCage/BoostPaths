"""Path of the exception price at a fixed depth, with the parent regions held fixed.

For each price a shared threshold competes with the best available exceptions.
A line has slope minus the number of paid exceptions. Recursive intersection
queries recover the upper envelope up to the stated numerical tolerance.
"""
from dataclasses import dataclass
import math
import numpy as np

from ..direction_kernel import njit
from .envelope import _sweep

TOL = 1.e-9


@dataclass(frozen=True)
class Line:
    amount: float
    count: int
    cut: int
    beta: float
    members: tuple
    exceptions: tuple

    def value(self,price):
        return self.amount-self.count*price


@njit(cache=True)
def _solve(centers,gains,weights,base):
    n = len(base)
    u,h,w = np.empty(n),np.empty(n),np.empty(n)
    events,tree = np.empty(2*n),np.empty((2*n,3))
    c,t,score = -1,0.,0.
    for i in range(len(centers)):
        k,upper = 0,0.
        for j in range(n):
            excess = gains[i,j]-base[j]
            if excess>0.:
                u[k],h[k],w[k] = centers[i,j],excess,weights[i,j]
                k += 1
                upper += excess
        if upper>score+1.e-11:
            y,b = _sweep(k,u,h,w,events,tree,score)
            if y>score+1.e-11:
                c,t,score = i,b,y
    return c,t,score


class Menu:
    """Arrays [cut, parent] of quadratic centers, peak gains and curvatures.

    A zero peak denotes a missing or dominated split. local[j] is the maximum
    available local gain, including any pair fee, before the exception price.
    """
    def __init__(self,centers,gains,weights,local):
        self.u,self.q,self.w,self.local = (
            np.ascontiguousarray(t,dtype=np.float64) for t in (centers,gains,weights,local))
        if (self.u.ndim!=2 or self.q.shape!=self.u.shape or self.w.shape!=self.u.shape
                or self.local.shape!=(self.u.shape[1],) or not self.local.size
                or not all(np.isfinite(v).all() for v in (self.u,self.q,self.w,self.local))
                or (self.local<0).any() or (self.q<0).any() or (self.w<=0).any()):
            raise ValueError("Invalid common cuts or local gains")

    def solve(self,price):
        if not math.isfinite(price) or price<0.:
            raise ValueError("Expected finite nonnegative price")
        base = np.maximum(0.,self.local-price)
        cut,t,score = _solve(self.u,self.q,self.w,base)
        shared = self.q[cut]-self.w[cut]*(self.u[cut]-t)**2 if cut>=0 else np.zeros(len(base))
        member = shared>base
        paid = (base>0.)&~member
        amount = float(shared[member].sum()+self.local[paid].sum())
        record = Line(amount,int(paid.sum()),int(cut),float(t),
                      tuple(map(int,np.flatnonzero(member))),tuple(map(int,np.flatnonzero(paid))))
        value = record.value(price)
        if abs(value-base.sum()-score)>TOL*(1.+abs(value)):
            raise ArithmeticError("Mismatched price oracle")
        return record

    def path(self):
        """Return the upper envelope for all nonnegative prices.

        The finite list can include lines tying only at price zero. No claim
        is made to enumerate all the co-optimal assignments at a breakpoint.
        """
        left = self.solve(0.)
        right = self.solve(float(self.local.max())+1.)
        lines = {left.count:left,right.count:right}
        todo = [(left,right)]
        while todo:
            a,b = todo.pop()
            if a.count<=b.count+1:
                continue
            x = max(0.,(a.amount-b.amount)/(a.count-b.count))
            hit = self.solve(x)
            excess = hit.value(x)-max(a.value(x),b.value(x))
            if excess<=TOL*(1.+abs(hit.value(x))):
                continue
            if not b.count<hit.count<a.count:
                raise ArithmeticError("Exception counts did not bracket the crossing")
            lines[hit.count] = hit
            todo.extend(((a,hit),(hit,b)))
        return tuple(lines[k] for k in sorted(lines,reverse=True))


def knots(lines):
    """First price of each regime, including a possible singleton at zero."""
    return [0.]+[max(0.,(a.amount-b.amount)/(a.count-b.count)) for a,b in zip(lines,lines[1:])]
