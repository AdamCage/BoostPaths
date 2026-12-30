"""Minimum guarded validation regret required to change a signed top-k list.

For each query the three component models, the trained stopping times and a
reference pool are fixed. An exact integer hull reduces a union of halfspaces.
One-dimensional convex boundary problems use floating-point subgradients.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from numbers import Integral

import numpy as np
from scipy.special import expit

from ..capped_paths.joint import transfers
from .pool import Adversary, _problem, _loss, solve


@dataclass(frozen=True)
class Boundary:
    lower: float
    upper: float
    weights: np.ndarray | None
    references: np.ndarray | None
    inside: int | None
    outside: int | None
    direction: int
    margin: float
    contrasts: int
    crossing: int
    solved: int


def _integer(values):
    parts = [float(x).as_integer_ratio() for x in values]
    scale = max(b for a,b in parts)
    return tuple(a*(scale//b) for a,b in parts)


def _turn(i,j,k):
    x,y,a = i
    u,v,b = j
    s,t,c = k
    return (u*a-x*b)*(t*a-y*c)-(s*a-x*c)*(v*a-y*b)


def _hull(margins,center):
    """Integer orientation of the centered, unit-intercept lines.

    Return either one counterexample already at the center or the outer
    vertices of the normalized rows. An empty hull means no possible crossing.
    """
    w = _integer(center)
    points = {}
    crosses = np.flatnonzero(margins.min(axis=1)<=0.)
    for j in crosses:
        a,b,c = _integer(margins[j])
        h = a*w[0]+b*w[1]+c*w[2]
        if h<=0:
            return int(j),[],len(crosses)
        # Homogeneous integer coordinates avoid rounding in orientation tests.
        key = (Fraction(b-a,h),Fraction(c-a,h))
        points.setdefault(key,((b-a,c-a,h),int(j)))
    ordered = [points[k] for k in sorted(points)]
    if len(ordered)<=2:
        return None,[i for _,i in ordered],len(crosses)
    def chain(items):
        closed = []
        for point,j in items:
            while len(closed)>1 and _turn(closed[-2][0],closed[-1][0],point)<=0:
                closed.pop()
            closed.append((point,j))
        return closed[:-1]
    result = chain(ordered)+chain(reversed(ordered))
    return None,[j for _,j in result],len(crosses)


def _segment(m):
    """Intersection of equality m.w=0 with the triangle, allowing a vertex."""
    eye = np.eye(3)
    heads = [eye[j] for j,u in enumerate(m) if u==0]
    for i,j in combinations(range(3),2):
        if m[i]<0<m[j] or m[j]<0<m[i]:
            a,b = abs(m[j]),abs(m[i])
            heads.append((a*eye[i]+b*eye[j])/(a+b))
    if len(heads) not in (1,2):
        raise ValueError("Expected a simplex boundary segment")
    return heads[0],heads[-1]


class Profile:
    """Share the validation objective across queries of the same pool."""
    def __init__(self,logits,y,pairs=None):
        self.f,self.y = _problem(logits,y)
        self.optimum = solve(self.f,self.y,pairs)
        from .pool import default_pairs
        self.attack = Adversary(self.y,default_pairs(self.y) if pairs is None else pairs)
        self.center = np.array(self.optimum.weights)
        self.anchor = self.f[:,0]
        self.base = _loss(self.y,self.anchor)

    def edge(self,m,tol=1.e-10):
        """Bisection with a valid supporting slope even at a tied exchange."""
        a,b = _segment(m)
        start = self.f@a
        delta = start-self.anchor
        step = self.f@(b-a)
        left,right = 0.,1.
        best,lower = np.inf,-np.inf
        for i in range(63):
            t = float(i) if i<2 else .5*(left+right)
            raw = start+t*step
            diff = delta+t*step
            ids = self.attack.witness(diff)
            rate = self.attack.sign[ids]@diff[ids]/len(diff)
            value = _loss(self.y,raw)-self.base+rate
            u = expit(raw)-self.y
            u[ids] += self.attack.sign[ids]
            slope = u@step/len(u)
            if value<best:
                best,weight = value,(1.-t)*a+t*b
            # The preceding interval brackets at least one global minimizer.
            lower = max(lower,value+min((left-t)*slope,(right-t)*slope))
            if best-lower<=tol:
                return float(min(lower,best)),float(best),weight
            if slope<0.:
                left = t
            else:
                right = t
        raise ArithmeticError("Unresolved mixture boundary")

    def boundary(self,phi,*,fraction=0.,baseline=None,k=3,slack=1.e-10):
        """phi[reference,field,path] is an exact single-reference game.

        The optional moment uses nominal reference logits at the deployed
        solution. References are free to change together with path weights.
        Bounds are for the absolute regret relative to the first path.
        """
        p = np.asarray(phi,dtype=float)
        if (p.ndim!=3 or not p.shape[0] or p.shape[0]%2 or p.shape[2]!=3 or
                not np.isfinite(p).all() or not isinstance(k,Integral) or isinstance(k,bool)
                or not 1<=k<p.shape[1] or not np.isfinite(slack) or slack<0.):
            raise ValueError("Invalid attribution panel")
        refs = transfers(len(p)//2,fraction,baseline)
        games = (refs@p.reshape(len(p),-1)).reshape(len(refs),-1,3)
        scores = games[0]@self.center
        order = np.argsort(-np.abs(scores),kind="stable")
        inside,outside = order[:k],order[k:]
        chosen = games[:,inside]*np.where(scores[inside]>=0,1.,-1.)[None,:,None]
        rivals = games[:,outside,None]*np.array([1.,-1.])[None,None,:,None]
        mat = (chosen[:,:,None,None,:]-rivals[:,None,:,:,:]-slack).reshape(-1,3)
        hit,rows,n = _hull(mat,self.center)
        opt = self.optimum
        if hit is not None:
            lo,hi,weight = opt.lower,opt.worst,self.center.copy()
        elif not rows:
            return Boundary(np.inf,np.inf,None,None,None,None,0,np.inf,len(mat),n,0)
        else:
            lo,hi = np.inf,np.inf
            for j in rows:
                lower,upper,point = self.edge(mat[j])
                lo = min(lo,lower)
                if upper<hi:
                    hit,hi,weight = j,upper,point
            # The exact optimum could lie just past a numerical center.
            # Convexity along that segment loses at most the free solve gap.
            lo = max(opt.lower,lo-opt.gap)
            if lo>hi+1.e-10:
                raise ArithmeticError("Inconsistent regret interval")
            lo = min(lo,hi)
        r,i,j,sign = np.unravel_index(hit,(len(refs),k,len(outside),2))
        return Boundary(lo,hi,weight,refs[r],int(inside[i]),int(outside[j]),
                        1-2*int(sign),float(mat[hit]@weight),len(mat),n,len(rows))
