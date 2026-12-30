"""Exact integration of the common prefix length and the local pruning forest.

A physical level has one shared input and one shared code-to-branch map. A
common coefficient for code j is centered separately inside every parent.
After switching to local coefficients, nested pruning never switches back.
"""
from math import exp, log, log1p, sqrt
import numpy as np

from ..direction_kernel import njit
from ..scale_paths.kernel import mixture
from ..subtree_kernel import contrast


@njit(cache=True)
def _solve(gram, score, ridge, power):
    """Solve (I + a C / lambda) u = a b / lambda by Cholesky."""
    n = len(score)
    l = np.empty((n,n))
    v = np.empty(n)
    z = 0.
    for i in range(n):
        tmp = power*score[i]/ridge
        for j in range(i+1):
            x = (1. if i==j else 0.) + power*gram[i,j]/ridge
            for k in range(j):
                x -= l[i,k]*l[j,k]
            if j<i:
                l[i,j] = x/l[j,j]
                tmp -= l[i,j]*v[j]
            else:
                l[i,j] = sqrt(x)
                z -= log(l[i,j])
        v[i] = tmp/l[i,i]
    for i in range(n-1,-1,-1):
        for j in range(i+1,n):
            v[i] -= l[j,i]*v[j]
        v[i] /= l[i,i]
        z += .5*power*score[i]*v[i]
    return v,z


@njit(cache=True)
def common(grad,mass,radix,ridge,power):
    """Single Gaussian on branch labels, not one independent draw per parent."""
    b = np.zeros(radix)
    c = np.zeros((radix,radix))
    delta = np.zeros(len(grad))
    active = False
    for start in range(0,len(grad),radix):
        h,g,count = 0.,0.,0
        for j in range(radix):
            h += mass[start+j]
            g += grad[start+j]
            count += int(mass[start+j]>0.)
        if count<2:
            continue
        active = True
        for j in range(radix):
            x = mass[start+j]
            b[j] += grad[start+j] - (x/h)*g
            c[j,j] += x
            for k in range(j+1):
                c[j,k] -= x*(mass[start+k]/h)
    if not active:
        return delta,0.,False
    v,z = _solve(c,b,ridge,power)
    for start in range(0,len(grad),radix):
        h,total = 0.,0.
        for j in range(radix):
            h += mass[start+j]
            total += mass[start+j]*v[j]
        if h>0.:
            for j in range(radix):
                delta[start+j] = v[j]-total/h
    return delta,z,True


@njit(cache=True)
def gate(z,prior):
    x,y = log(prior)+z,log1p(-prior)
    normalizer = max(x,y)+log1p(exp(-abs(x-y)))
    return exp(x-normalizer),normalizer


@njit(cache=True)
def estimate(ids,fanout,g,h,ridge,power,prior,mixed,cut):
    """cut=-1 integrates a uniform prefix, -2 pools every level, 0 is all local."""
    depth = len(fanout)
    offsets = np.zeros(depth+2,np.int64)
    offsets[1] = 1
    for j in range(depth):
        offsets[j+2] = offsets[j+1]+fanout[j]*(offsets[j+1]-offsets[j])
    size = offsets[depth+1]
    grad,mass = np.zeros(size),np.zeros(size)
    for i in range(len(ids)):
        grad[offsets[depth]+ids[i]] += g[i]
        mass[offsets[depth]+ids[i]] += h[i]
    delta,combined = np.zeros(size),np.zeros(size)
    logz = np.zeros(size)
    retain = np.ones(size)
    active = np.zeros(size,np.bool_)
    level = np.zeros(depth)
    shared = np.zeros(depth)
    for j in range(depth-1,-1,-1):
        r,start,end = fanout[j],offsets[j+1],offsets[j+2]
        for k in range(offsets[j],start):
            a = start+(k-offsets[j])*r
            descendants = 0.
            for c in range(a,a+r):
                grad[k] += grad[c]
                mass[k] += mass[c]
                descendants += logz[c]
            if mixed:
                v,z,on = mixture(grad[a:a+r],mass[a:a+r],ridge,power)
            else:
                v,z,on = contrast(grad[a:a+r],mass[a:a+r],ridge,power)
            delta[a:a+r] = v
            if on:
                active[k] = True
                retain[k],logz[k] = gate(z+descendants,prior)
            else:
                logz[k] = descendants
        v,z,on = common(grad[start:end],mass[start:end],r,ridge,power)
        if on:
            shared[j],level[j] = gate(z,prior)
            combined[start:end] = v
    # Possible switch depths. Forest roots have independent marginal likelihoods.
    weights = np.zeros(depth+1)
    left = 0.
    for j in range(depth+1):
        weights[j] = left
        for k in range(offsets[j],offsets[j+1]):
            weights[j] += logz[k]
        if j<depth:
            left += level[j]
    if cut==-1:
        top = weights.max()
        weights = np.exp(weights-top)
        total = weights.sum()
        evidence = top+log(total/(depth+1))
        weights /= total
    else:
        pos = depth if cut==-2 else cut
        if pos<0 or pos>depth:
            raise ValueError("Invalid common prefix")
        evidence = weights[pos]
        weights[:] = 0.
        weights[pos] = 1.
    # Mass entering a local root equals new switch mass plus surviving local
    # mass from above. Common levels do not require a surviving local ancestor.
    suffix = np.zeros(depth+1)
    for j in range(depth-1,-1,-1):
        suffix[j] = suffix[j+1]+weights[j+1]
    survive = np.zeros(size)
    probs = np.zeros(offsets[depth])
    step = np.empty(size)
    step[0] = power*grad[0]/(ridge+power*mass[0])
    for j in range(depth):
        r = fanout[j]
        share = suffix[j]*shared[j]
        for k in range(offsets[j],offsets[j+1]):
            use = retain[k]*(weights[j]+survive[k])
            probs[k] = use+share
            a = offsets[j+1]+(k-offsets[j])*r
            for c in range(a,a+r):
                survive[c] = use
                step[c] = step[k]+use*delta[c]+share*combined[c]
    return step[offsets[depth]:].copy(),probs,active[:offsets[depth]].copy(),evidence,weights
