"""An expert-switching root with a conditional holdout check."""
from dataclasses import dataclass, replace
from math import comb, log
import numpy as np

from ..bit_screen import packed, scores
from ..grown_routes.search import candidates, grow
from ..route_alignment import refine
from ..fork_table import ForkTable


@dataclass(frozen=True)
class Sign:
    column: int
    cut: int
    direction: int

    def apply(self,grid):
        return np.where(grid[self.column]>=self.cut,self.direction,-self.direction)


@dataclass(frozen=True)
class Rule:
    left: Sign
    right: Sign
    columns: tuple
    cuts: tuple
    orientation: int

    def regime(self,grid):
        out = np.full(grid.shape[1],self.orientation)
        for j,k in zip(self.columns,self.cuts,strict=True):
            out[grid[j]<k] *= -1
        return out

    def transfer(self,old,new):
        def nearest(j,k):
            # Preserve the physical gap as closely as possible on the refit grid.
            if not len(new[j]):
                raise ValueError("A varying field became constant during refit")
            return 1+int(np.argmin(abs(new[j]-old[j][k-1])))
        a,b = self.left,self.right
        return replace(self,left=replace(a,cut=nearest(a.column,a.cut)),
                       right=replace(b,cut=nearest(b.column,b.cut)),
                       cuts=tuple(nearest(j,k) for j,k in zip(self.columns,self.cuts,strict=True)))


def pair(grid,sizes,y,groups,rows):
    """Select two distinct original fields by best squared centered sign score."""
    out = []
    target = y[rows]-y[rows].mean()
    for col in np.flatnonzero(sizes>=2):
        v = grid[col,rows]
        count = np.bincount(v,minlength=sizes[col]).cumsum()[:-1]
        grad = np.bincount(v,weights=target,minlength=sizes[col]).cumsum()[:-1]
        numer = -2.*grad
        gain = numer**2/(4.*count*(1.-count/len(rows))+4.)
        gain[np.minimum(count,len(rows)-count)<max(2,len(rows)//16)] = 0.
        i = int(np.argmax(gain))
        if gain[i]>0.:
            out.append((float(gain[i]),Sign(int(col),i+1,1 if numer[i]>0. else -1)))
    out.sort(key=lambda t:-t[0])
    if not out:
        return None
    a = out[0][1]
    for _,b in out[1:]:
        if groups[a.column]!=groups[b.column]:
            return a,b
    return None


def search(encoded,y,groups,seed,method="switch"):
    """Use only the inner fit. No validation labels or validation rows enter the search."""
    if method not in ("switch","marginal","axis"):
        raise ValueError("Unknown screen")
    grid,_,sizes,coords = encoded
    if len(y)<128:
        return None
    rng = np.random.default_rng([seed,221])
    rows = rng.permutation(len(y))[:24576]
    experts = pair(grid,sizes,y,groups,rows)
    if experts is None:
        return None
    a,b = experts
    cols = np.flatnonzero((sizes>=2)&(groups!=groups[a.column])&(groups!=groups[b.column]))
    if len(cols)>24:
        cols = np.sort(rng.choice(cols,size=24,replace=False))
    av,bv = a.apply(grid),b.apply(grid)
    focus = rows[av[rows]!=bv[rows]][:4096]
    if not len(cols) or len(focus)<64:
        return None
    target = (2.*y-1.)*av
    train,grad = (rows[:4096],2.*y-1.) if method=="marginal" else (focus,target)
    h = np.ones(len(y))
    terms = candidates(len(cols))
    best,winner = 0.,None
    # Shortlist per order and anchor before refining cuts in the physical grid.
    for anchor in (8,5,11):
        shifted = coords if anchor==8 else coords+(8-anchor)
        values = scores(*packed(grid,shifted,cols,train,grad,h),terms,len(train),4.)
        start = 0
        for n in range(1,(1 if method=="axis" else min(4,len(cols)))+1):
            stop = start+comb(len(cols),n)
            for i in np.argsort(-values[start:stop],kind="stable")[:8]+start:
                used = cols[terms[i,:n]]
                cuts = np.array([np.searchsorted(coords[c,:sizes[c]],anchor) for c in used])
                if np.any((cuts==0)|(cuts==sizes[used])):
                    continue
                if method=="axis":
                    value,cuts = refine(grid,sizes,used,train,grad,h,cuts,4.,2)
                else:
                    value,used,cuts = grow(grid,sizes,cols,train,grad,h,4.,used,cuts)
                if value>best:
                    best = value
                    winner = Rule(a,b,tuple(map(int,used)),tuple(map(int,cuts)),1)
            start = stop
    if winner is None:
        return None
    sign = winner.regime(grid)[focus]
    return replace(winner,orientation=1 if target[focus]@sign>=0. else -1)


def confirm(rule,grid,y,alpha=.01):
    """One pre-oriented contrast. Under the conditional null, the bound is one-sided."""
    if not 0.<alpha<1.:
        raise ValueError("Expected 0 < alpha < 1")
    a,b,u = rule.left.apply(grid),rule.right.apply(grid),rule.regime(grid)
    d = a*u
    w = np.zeros(len(y))
    for sign in (-1,1):
        idx = (a==sign)&(b!=sign)
        if idx.any():
            w[idx] = d[idx]-d[idx].mean()
    norm = float(w@w)
    statistic = float(w@(2.*y-1.))
    threshold = float(np.sqrt(2.*norm*log(1./alpha)))
    return dict(disagree=int((a!=b).sum()),norm=norm,statistic=statistic,
                threshold=threshold,passed=bool(norm>0. and statistic>threshold))


def build(rule,encoded,y):
    """One actual branching decision, then a different learned expert in each child."""
    grid,cuts,sizes,coords = encoded
    a,b = rule.left,rule.right
    root = len(rule.columns)
    desc = np.zeros((3,5),np.int32)
    routes = np.zeros((3,max(31,int(sizes.max()))),np.uint8)
    desc[0,0] = root
    desc[0,1:1+root] = rule.columns
    adapted = coords.copy()
    for j,k in zip(rule.columns,rule.cuts,strict=True):
        adapted[j,:k] = 0
        adapted[j,k:] = 15
    if root==1:
        routes[0,:sizes[rule.columns[0]]] = (np.arange(sizes[rule.columns[0]])>=rule.cuts[0])==(rule.orientation>0)
    else:
        for i in range(1<<root):
            # For a pair, the joint 4x4 code uses positions 0 and 3 along each axis.
            j = (i//2)*12+3*(i%2) if root==2 else i
            routes[0,j] = int(rule.orientation*(-1)**(root-i.bit_count())>0)
    for i,expert in enumerate((b,a),1):
        desc[i,:2] = 1,expert.column
        routes[i,:sizes[expert.column]] = ((np.arange(sizes[expert.column])>=expert.cut)==(expert.direction>0))
    fields = np.array(sorted([*rule.columns,a.column,b.column]),np.int64)
    tree = ForkTable(desc,routes,np.array([2,2],np.int64),np.zeros(4),fields,adapted)
    ids = tree.indices(grid)
    total = np.bincount(ids,minlength=4)
    ones = np.bincount(ids,weights=y,minlength=4)
    tree.values[:] = np.log((ones+1.)/(total-ones+1.))
    return (0.,cuts,sizes,[tree])
