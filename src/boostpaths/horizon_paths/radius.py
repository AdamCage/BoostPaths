"""Minimum reference reweighting that can change a signed top-k display.

The first m references initially have mass 1/m each. All admissible weights
are in [0,1/m] and sum to one. Optionally require the same average reference
score. The exact geometric algorithm below is for small reference panels.
It returns a witness on the boundary, not a significance level.
"""
from dataclasses import dataclass
from itertools import combinations
from math import comb
from numbers import Integral

from numba import njit
import numpy as np


@dataclass(frozen=True)
class Boundary:
    distance: float             # +inf when every weight vector preserves the display
    weights: np.ndarray | None
    selected: int | None        # index of the selected feature whose lead is lost
    outside: int | None
    direction: int              # sign for the challenger, or zero if unreachable


def _integer_offsets(b):
    # The geometry is especially sensitive to near-ties at the hyperplane.
    # Lift the *represented* binary64 scores onto one exact integer scale.
    ratios = [float(v).as_integer_ratio() for v in b]
    scale = max(d for _,d in ratios)
    return [a*(scale//d) for a,d in ratios]


def _geometry(b,m):
    """Vertices and a covering graph of the section of a hypersimplex.

    Pure subsets and all straddling single-swap edges suffice for vertices.
    Keep pairs belonging to a common face with at most three free slots.
    The extra segments, when present, are feasible and harmless.
    """
    n = len(b)
    scores = _integer_offsets(b)
    target = sum(scores[:m])
    points, fixed = [], []
    masks, height, rows = [], {}, {}
    for ids in combinations(range(n),m):
        mask = sum(1<<i for i in ids)
        masks.append(mask)
        height[mask] = sum(scores[i] for i in ids)-target
        q = np.zeros(n)
        q[list(ids)] = 1./m
        rows[mask] = q
        if height[mask]==0:
            points.append(q)
            fixed.append((mask,mask))
    for mask in masks:
        a = height[mask]
        if a>=0:
            continue
        for i in range(n):
            if not (mask>>i)&1:
                continue
            for j in range(n):
                if (mask>>j)&1:
                    continue
                other = mask^(1<<i)^(1<<j)
                c = height[other]
                if c>0:
                    points.append((c/(c-a))*rows[mask]+(-a/(c-a))*rows[other])
                    fixed.append((mask & other,mask | other))
    vertices = np.asarray(points)
    costs = vertices[:,m:].sum(axis=1)
    edges = []
    order = np.argsort(costs,kind="stable").tolist()
    for pos,u in enumerate(order):
        for v in order[pos+1:]:
            if costs[u]>=costs[v]:
                continue
            ones = fixed[u][0] & fixed[v][0]
            occupied = fixed[u][1] | fixed[v][1]
            if (ones^occupied).bit_count()<=3:
                edges.append((u,v))
    return vertices,costs,np.asarray(edges,dtype=np.int64).reshape(-1,2)


@njit(cache=True)
def _hit(scores,chosen,challengers,costs,edges,slack):
    """Linear inequalities along feasible segments. No optimizer tolerance."""
    radius = np.inf
    first,second,weight = -1,-1,0.
    who,rival,direction = -1,-1,0
    for v in range(len(costs)):
        if costs[v]>=radius:
            continue
        i = chosen[0]
        j = challengers[0]
        for q in chosen:
            if np.sign(scores[0,q])*scores[v,q]<np.sign(scores[0,i])*scores[v,i]:
                i = q
        for q in challengers:
            if abs(scores[v,q])>abs(scores[v,j]):
                j = q
        if np.sign(scores[0,i])*scores[v,i]-abs(scores[v,j])<=slack:
            radius,first,second,weight = costs[v],v,v,0.
            who,rival,direction = i,j,1 if scores[v,j]>=0 else -1
    if radius==0. or not np.isfinite(radius):
        return radius,first,second,weight,who,rival,direction
    for u,v in edges:
        if costs[u]>=radius:
            continue
        for i in chosen:
            sign = np.sign(scores[0,i])
            left = sign*scores[u,i]-slack
            right = sign*scores[v,i]-slack
            for j in challengers:
                if right>abs(scores[v,j]):
                    continue
                for orient in (-1,1):
                    a = left-orient*scores[u,j]
                    z = right-orient*scores[v,j]
                    if z<=0. and a>0.:
                        t = a/(a-z)
                        r = costs[u]+t*(costs[v]-costs[u])
                        if r<radius:
                            radius,first,second,weight = r,u,v,t
                            who,rival,direction = i,j,orient
    return radius,first,second,weight,who,rival,direction


class ReferencePanel:
    """Precompute the feasible geometry once for many queries to one model.

    Pass baseline logits in the order [originals, reserves]. With fixed=False,
    only the weight cap and the unit sum are enforced. The geometric solver
    is intended for short panels. Use the scalar dual for larger problems.
    """
    def __init__(self,base,m,*,fixed=True):
        b = np.asarray(base,dtype=float)
        if (b.ndim!=1 or not np.isfinite(b).all() or isinstance(m,bool)
                or not isinstance(m,Integral) or not 1<=m<len(b)):
            raise ValueError("Expected finite scores and 0 < m < number of rows")
        m = int(m)
        if comb(len(b),m)*m*(len(b)-m)>12000:
            raise ValueError("Panel too large for explicit subset geometry")
        self.base = b.copy()
        self.m = m
        self.fixed = fixed
        self.vertices,self.costs,self.edges = _geometry(b if fixed else np.zeros_like(b),m)

    def boundary(self,phi,*,k=3,slack=0.):
        """phi[r,j] is the contribution of field j relative to reference r.

        Return the first TV distance allowing a signed selected score to be
        at most slack above an outside magnitude. Ties count as loss of the
        guarantee. For a finite positive radius the returned weights realize
        such a boundary. A zero radius also covers an initial tie.
        """
        x = np.asarray(phi,dtype=float)
        if (x.ndim!=2 or len(x)!=len(self.base) or not np.isfinite(x).all()
                or not np.isfinite(slack) or slack<0. or isinstance(k,bool)
                or not isinstance(k,Integral) or not 1<=k<x.shape[1]):
            raise ValueError("Expected a finite contribution table, 0 < k < width and slack >= 0")
        scores = self.vertices@x
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite weighted contributions")
        order = np.argsort(-np.abs(scores[0]),kind="stable")
        d,u,v,w,i,j,s = _hit(scores,order[:k],order[k:],self.costs,self.edges,float(slack))
        if not np.isfinite(d):
            return Boundary(np.inf,None,None,None,0)
        weights = (1.-w)*self.vertices[u]+w*self.vertices[v]
        return Boundary(float(d),weights,int(i),int(j),int(s))
