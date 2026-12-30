"""Exact averaging over locally ordered, pruned hierarchies of selected bits."""
from functools import lru_cache
from math import exp, log, log1p

import numpy as np

from ..direction_kernel import njit


@lru_cache(maxsize=7)
def topology(depth):
    """Digit 0 is free, 1 means left, 2 means right. First bit is most significant."""
    if not 0<=depth<=6:
        raise ValueError("Expected 0 to 6 tests")
    steps = [3**i for i in reversed(range(depth))]
    offsets, edges, leaves = [0], [], []
    for s in range(3**depth):
        free = [k for k in steps if (s//k)%3==0]
        if not free:
            leaves.append(s)
        for i in free:
            edges.append((s+i,s+2*i,-1,-1))
        for a,i in enumerate(free):
            for j in free[a+1:]:
                edges.append((s+i+j,s+i+2*j,s+2*i+j,s+2*i+2*j))
        offsets.append(len(edges))
    return (np.asarray(offsets,np.int64),np.asarray(edges,np.int64).reshape(-1,4),
            np.asarray(leaves,np.int64),np.asarray(steps,np.int64))


@njit(cache=True)
def _integral(grad,mass,offset,edges,leaves,steps,ridge,power,prior,mode):
    """Inside evidence, outside visitation and a subset sum for all addresses.

    mode 0 keeps the first feasible binary split, 1 permits any single
    free bit, 2 also permits a pure interaction with four descendants.
    """
    size = len(offset)-1
    g,h = np.zeros(size),np.zeros(size)
    for i in range(len(leaves)):
        g[leaves[i]],h[leaves[i]] = grad[i],mass[i]
    z = np.zeros(size)
    prob = np.zeros(len(edges))
    coeff = np.zeros(len(edges))
    stop = log1p(-prior)
    single = np.zeros(size,np.int64)
    double = np.zeros(size,np.int64)
    for s in range(size-1,-1,-1):
        a,b = offset[s],offset[s+1]
        if a==b:
            continue
        i,j = edges[a,0],edges[a,1]
        g[s],h[s] = g[i]+g[j],h[i]+h[j]
        if h[s]<=0.:
            continue
        # The direction has entries sign / h. It needs no explicit basis.
        for e in range(a,b):
            i,j,k,l = edges[e]
            if k>=0 and mode<2:
                break
            if h[i]<=0. or h[j]<=0.:
                continue
            u,v = 1./h[i],1./h[j]
            num = g[i]*u-g[j]*v
            info,norm = u+v,u*u+v*v
            child = z[i]+z[j]
            if k>=0:
                if h[k]<=0. or h[l]<=0.:
                    continue
                x,y = 1./h[k],1./h[l]
                num += g[l]*y-g[k]*x
                info += x+y
                norm += x*x+y*y
                child += z[k]+z[l]
                double[s] += 1
            else:
                single[s] += 1
            coeff[e] = power*num/(ridge*norm+power*info)
            prob[e] = child+.5*(power*coeff[e]*num-log1p(power*info/(ridge*norm)))
            if mode==0:
                b = e+1
                break
        if not single[s]:
            continue
        p = .5*prior if double[s] else prior
        one = log(p/single[s])
        two = log(p/double[s]) if double[s] else 0.
        top = stop
        for e in range(a,b):
            i,j,k,l = edges[e]
            if h[i]<=0. or h[j]<=0. or (k>=0 and (mode<2 or h[k]<=0. or h[l]<=0.)):
                prob[e] = -np.inf
            else:
                prob[e] += two if k>=0 else one
                top = max(top,prob[e])
        den = exp(stop-top)
        for e in range(a,b):
            prob[e] = exp(prob[e]-top)
            den += prob[e]
        z[s] = top+log(den)
        for e in range(a,b):
            prob[e] /= den

    reach,inc = np.zeros(size),np.zeros(size)
    reach[0] = 1.
    inc[0] = power*g[0]/(ridge+power*h[0])
    nodes = splits = below = pairs = root = root_pair = 0.
    for s in range(size):
        if not single[s] or reach[s]==0.:
            continue
        nodes += 1.
        total = 0.
        for e in range(offset[s],offset[s+1]):
            r = reach[s]*prob[e]
            if r==0.:
                continue
            total += r
            i,j,k,l = edges[e]
            reach[i] += r
            reach[j] += r
            inc[i] += r*coeff[e]/h[i]
            inc[j] -= r*coeff[e]/h[j]
            if k>=0:
                reach[k] += r
                reach[l] += r
                inc[k] -= r*coeff[e]/h[k]
                inc[l] += r*coeff[e]/h[l]
                pairs += r
                if s==0:
                    root_pair += r
        splits += total
        below += 1. if total<.5 else 0.
        if s==0:
            root = total
    # Broadcast each increment to all full addresses extending this subcube.
    for t in steps:
        for i in range(0,size,3*t):
            for j in range(i,i+t):
                inc[j+t] += inc[j]
                inc[j+2*t] += inc[j]
    return inc[leaves],np.array([nodes,splits,below,z[0],pairs,root,root_pair])


def solve(grad,mass,depth,mode,*,ridge=3.,power=.5,prior=.65):
    """Integrate contrasts. The common Newton intercept is a separate shared term."""
    g,h = np.asarray(grad,np.float64),np.asarray(mass,np.float64)
    if (mode not in (0,1,2) or not 0<prior<1 or not 0<ridge<np.inf or not 0<power<=1
            or not isinstance(depth,(int,np.integer)) or not 0<=depth<=6
            or g.shape!=(1<<depth,) or h.shape!=g.shape or not np.isfinite(g).all()
            or not np.isfinite(h).all() or np.any(h<0.) or np.any((h==0.)&(g!=0.))):
        raise ValueError("Invalid address statistics or model")
    return _integral(g,h,*topology(depth),ridge,power,prior,mode)
