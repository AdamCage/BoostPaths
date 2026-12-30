"""Reconstruct the first tree's local menus, holding ancestors fixed."""
from dataclasses import asdict
import math
import numpy as np

from boostpaths.canopy_paths.model import _encode
from boostpaths.canopy_paths.kernel import _add,_totals
from boostpaths.pooled_paths.kernel import _fallback,_divide,_propose
from boostpaths.pooled_paths.frontier import Menu,knots
from research.pooled248.data import digest
from research.pooled248.ledger import require


def extract(model,train,depth):
    x,y = train
    x = _encode(x,model.thresholds_)
    sizes = np.array([len(c) for c in model.thresholds_],dtype=np.int32)
    bins = int(sizes.max())+1
    n = len(y)
    e = math.exp(-abs(model.intercept_))
    p = (1. if model.intercept_>=0. else e)/(1.+e)
    g = y.astype(float)-p
    h = np.full(n,e/((1.+e)*(1.+e))+model.stabilizer_)
    hist = np.empty((x.shape[1],bins,3))
    small = np.empty_like(hist)
    rule = np.empty(5,np.int32)
    rows = np.arange(n)
    nodes = [(0,0,n)]
    for layer in range(depth+1):
        next_nodes = []
        require(len(nodes)==model.levels_[0,layer,0],"Changed parent regions")
        if layer==depth:
            shape = bins*x.shape[1],len(nodes)
            u,q,w = np.zeros(shape),np.zeros(shape),np.ones(shape)
            length = np.empty(shape[0],np.int32)
            upper = np.empty(shape[0])
            L = []
        for i,(k,lo,hi) in enumerate(nodes):
            hist.fill(0.)
            _add(hist,x,g,h,rows,lo,hi,1)
            grad,hess = _totals(hist)
            value = _fallback(hist,small,sizes,x,rows,lo,hi,grad,hess,model.l2,model.min_leaf,
                              g,h,0.,model.fee_,True,rule)
            if layer==depth:
                L.append(value)
                length.fill(0)
                upper.fill(0.)
                # Use distinct parents as columns here, never a compressed
                # contributor list. The local option will be repriced later.
                _propose(hist,sizes,hi-lo,grad,hess,model.l2,model.min_leaf,model.rho_,0.,
                         length,upper,u[:,i:i+1],q[:,i:i+1],w[:,i:i+1])
                continue
            a,t,b,v,mask = model.rules_[0,k]
            if a>=0:
                mid,_,_ = _divide(x,rows,lo,hi,a,t,b,v,mask,g,h)
                for child,l,r in ((2*k+1,lo,mid),(2*k+2,mid,hi)):
                    if r-l>=2*model.min_leaf:
                        next_nodes.append((child,l,r))
        if layer==depth:
            valid = np.flatnonzero(q.max(axis=1)>0.)
            return nodes,Menu(u[valid],q[valid],w[valid],L),valid,bins
        nodes = next_nodes


def inspect(model,train):
    """Last eligible layer among indices 1 through 4, with at least two parents."""
    levels = model.levels_[0]
    indices = [i for i in range(1,min(5,len(levels))) if levels[i,0]>=2]
    if not indices:
        return None
    depth = indices[-1]
    nodes,menu,valid,bins = extract(model,train,depth)
    price = model.price_
    rows = menu.path()
    starts = knots(rows)
    def row(v):
        cut = int(valid[v.cut]) if v.cut>=0 else -1
        return {**asdict(v),"cut":cut}
    grid = sorted(set([0.,price*.5,price,price*2.,*starts,
                       *((a+b)/2 for a,b in zip(starts,starts[1:]))]))
    error = 0.
    probes = []
    for value in grid:
        item = menu.solve(value)
        estimate = max(r.value(value) for r in rows)
        error = max(error,abs(item.value(value)-estimate))
        if value in (0.,.5*price,price,2.*price):
            probes.append(dict(price=value,**row(item)))
    err = abs(menu.solve(price).value(price)-levels[depth,9])
    require(max(error,err)<1.e-6,"Level envelope mismatch")
    return dict(depth=depth,parents=[k for k,_,_ in nodes],thresholds=len(valid),bins=bins,
                design=digest(menu.q,menu.w,menu.u,menu.local),price=price,
                deployed=float(levels[depth,9]),error=error,reconstruction=float(err),
                path=[dict(start=x,**row(v)) for x,v in zip(starts,rows)],probes=probes)
