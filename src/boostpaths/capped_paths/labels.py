"""Sufficient label-change budgets for a fixed calibration design and ranking."""
from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np

from .certificate import _Loss


@dataclass(frozen=True)
class Envelope:
    n: int
    global_norm: float
    local_norm: float
    residual: float

    def __post_init__(self):
        if (not isinstance(self.n,Integral) or isinstance(self.n,bool) or self.n<1 or
                not all(isfinite(x) and x>=0. for x in
                        (self.global_norm,self.local_norm,self.residual))):
            raise ValueError("Invalid calibration geometry")

    def excess(self,k):
        """Upper bound on the OLD objective excess after any k binary label changes."""
        if not isinstance(k,Integral) or isinstance(k,bool) or not 0<=k<=self.n:
            raise ValueError("Invalid flip count")
        bound = .5*(int(k)*self.global_norm)**2
        q = int(k)*self.local_norm
        alpha = 1.-self.local_norm*(self.residual+q)
        if alpha>0.:
            bound = min(bound,.5*q*q/alpha)
        return bound

    def protect(self,lower):
        """Return -1 if even the nominal ranking is not certified, else a sufficient count."""
        if not isfinite(lower) or lower<0.:
            raise ValueError("Invalid boundary")
        lo,hi = -1,int(self.n)+1
        while hi-lo>1:
            mid = (lo+hi)//2
            if self.excess(mid)<lower:
                lo = mid
            else:
                hi = mid
        return lo


def envelope(raw,y,x,theta):
    """Use the Hessian at a supplied center, which need not be exactly optimal."""
    loss = _Loss(raw,y,x)
    theta = np.asarray(theta,dtype=np.float64)
    if theta.shape!=loss.scale.shape or not np.isfinite(theta).all():
        raise ValueError("Invalid center")
    v = theta*loss.scale
    g,h = loss.derivatives(v)
    lower = np.linalg.cholesky(h)
    def maximum(a):
        return float(np.max(np.linalg.norm(a,axis=1)))
    local = maximum(np.linalg.solve(lower,loss.x.T).T)
    error = float(np.linalg.norm(np.linalg.solve(lower,g)))+loss.grad_error(v)
    return Envelope(len(loss.raw),maximum(loss.x),local,error)
