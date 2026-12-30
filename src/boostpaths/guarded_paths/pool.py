"""Worst-case *relative* log loss over a triangle of fixed prediction vectors.

The solver uses one ray of the triangle at a time. Two coordinates suffice
regardless of the number of validation examples or the number of possible
label changes. All objective values and slopes are in mean loss units.
"""
from dataclasses import dataclass
from math import isqrt, isfinite
from numbers import Integral, Real

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class Solution:
    weights: tuple
    clean: float
    surcharge: float
    worst: float
    lower: float
    rays: int

    @property
    def gap(self):
        return self.worst-self.lower


def default_pairs(y):
    """Fixed scaling for this study. Each exchange changes two labels."""
    y = np.asarray(y)
    if y.ndim!=1 or not y.size or not np.isin(y,(0,1)).all():
        raise ValueError("Expected a binary label vector")
    return min(isqrt(len(y))//4,int(np.sum(y==0)),int(np.sum(y==1)))


def _problem(logits,y):
    f,y = np.asarray(logits,dtype=float),np.asarray(y,dtype=float)
    if (f.ndim!=2 or len(f)==0 or f.shape[1]!=3 or y.shape!=(len(f),) or
            not np.isfinite(f).all() or not np.isin(y,(0,1)).all()):
        raise ValueError("Expected three finite logit columns and binary labels")
    return np.ascontiguousarray(f),y


def _count(k,n):
    if not isinstance(k,Integral) or isinstance(k,bool) or not 0<=k<=n:
        raise ValueError("Infeasible number of changes")
    return int(k)


def _large(v,k):
    # Signed dot products in the same order are deterministic for a fixed input.
    ids = np.argpartition(v,len(v)-k)[-k:]
    return ids[np.argsort(-v[ids],kind="stable")]


class Adversary:
    """Find a worst set of up to k exchanges, or up to k unrestricted flips."""
    def __init__(self,y,k,*,paired=True):
        self.y = np.asarray(y)
        if (self.y.ndim!=1 or not self.y.size or not np.isin(self.y,(0,1)).all()
                or not isinstance(paired,bool)):
            raise ValueError("Binary labels and a Boolean pairing flag required")
        self.paired = paired
        self.positive = np.flatnonzero(self.y==1)
        self.negative = np.flatnonzero(self.y==0)
        n = min(len(self.positive),len(self.negative)) if paired else len(y)
        self.k = _count(k,n)
        self.sign = 2.*self.y-1.

    def witness(self,direction):
        """Indices to flip. A zero-cost move is omitted."""
        v = np.asarray(direction,dtype=float)
        if v.shape!=self.y.shape or not np.isfinite(v).all():
            raise ValueError("Invalid logit change")
        if not self.k:
            return np.empty(0,dtype=np.intp)
        if self.paired:
            p = self.positive[_large(v[self.positive],self.k)]
            n = self.negative[_large(-v[self.negative],self.k)]
            use = v[p]>v[n]
            return np.concatenate([p[use],n[use]])
        z = self.sign*v
        idx = _large(z,self.k)
        return idx[z[idx]>0.]


def _loss(y,f):
    return float(np.mean(np.logaddexp(0.,(1.-2.*y)*f)))


def characterize(logits,y,weights,k,*,paired=True):
    """Direct attack and independent rescoring at fixed coefficients."""
    f,y = _problem(logits,y)
    w = np.asarray(weights,dtype=float)
    if (w.shape!=(3,) or not np.isfinite(w).all() or np.min(w)<0 or
            abs(float(w.sum())-1.)>1.e-12):
        raise ValueError("Expected nonnegative coefficients that sum to one")
    a,b = f[:,0],f@w
    ids = Adversary(y,k,paired=paired).witness(b-a)
    z = y.copy()
    z[ids] = 1.-y[ids]
    return _loss(y,b)-_loss(y,a),_loss(z,b)-_loss(z,a),ids


def _radius(y,prior,d,surcharge):
    """Minimize the convex smooth objective on the closed ray [0,1]."""
    def derivative(t):
        p = expit(prior+t*d)
        return float((p-y)@d)/len(y)+surcharge,p
    v,p = derivative(0.)
    if v>=0.:
        return 0.,p
    v,p = derivative(1.)
    if v<=0.:
        return 1.,p
    lo,hi,t = 0.,1.,.5
    for _ in range(110):
        v,p = derivative(t)
        if abs(v)<=5.e-14 or hi-lo<=2.e-16:
            return t,p
        if v<0:
            lo = t
        else:
            hi = t
        curvature = float(np.mean(p*(1.-p)*d*d))
        step = t-v/curvature if curvature>0. else -1.
        t = step if lo<step<hi and _<45 else (lo+hi)/2
    raise ArithmeticError("Radial optimum did not converge")


def solve(logits,y,k=None,*,paired=True,tol=1.e-10):
    """Minimize the maximum paired loss difference vs the first column.

    k counts disjoint positive/negative exchanges for paired=True and single
    changes otherwise. None uses the study's square-root rule. The witness
    bound is conditional on the three fixed columns, including stopping times.
    """
    f,y = _problem(logits,y)
    if not isinstance(tol,Real) or isinstance(tol,bool) or not isfinite(tol) or tol<=0.:
        raise ValueError("Expected a positive tolerance")
    if k is None:
        k = default_pairs(y)*(1 if paired else 2)
    attack = Adversary(y,k,paired=paired)
    prior = f[:,0].copy()
    loss = _loss(y,prior)
    a = f[:,1]-prior
    b = f[:,2]-prior
    left,right = 0.,1.
    discarded = float("inf")
    best,weights,clean,fee = 0.,(1.,0.,0.),0.,0.
    # A supporting plane at t*(z,1-z) is valid also at t=0. Its
    # directional slope decides which angular half can be discarded.
    for i in range(64):
        z = (0. if i==0 else 1.) if i<2 else .5*(left+right)
        d = z*a+(1.-z)*b
        ids = attack.witness(d)
        rate = float(attack.sign[ids]@d[ids])/len(y)
        t,p = _radius(y,prior,d,rate)
        nominal = _loss(y,prior+t*d)-loss
        value = nominal+t*rate
        if value<best:
            best,weights,clean,fee = value,(1.-t,t*z,t*(1.-z)),nominal,t*rate

        u = p-y
        u[ids] += attack.sign[ids]
        g1,g2 = float(u@a)/len(u),float(u@b)/len(u)
        g = z*g1+(1.-z)*g2
        intercept = value-t*g
        # The minimum of the supporting plane on a sector is attained
        # at the origin or one of its outer endpoints.
        closed = intercept+min(0.,g)
        if g1>=g2:
            right = z
            far = left
        else:
            left = z
            far = right
        discarded = min(discarded,closed)
        lower = min(best,discarded,intercept+min(0.,g,far*g1+(1.-far)*g2))
        if not np.isfinite([value,g1,g2,lower]).all():
            raise ArithmeticError("Ill-scaled logits")
        if best-lower<=tol:
            return Solution(weights,clean,fee,best,lower,i+1)
        if left==right:
            break
    raise ArithmeticError("Angular optimum not certified at the requested tolerance")
