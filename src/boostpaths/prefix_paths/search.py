"""Search for a common branch alphabet across parents within each level."""
from math import exp, log, log1p
import numpy as np

from ..direction_kernel import njit
from ..fork_kernel import conditional_gain, popcount
from ..branch_table import _buckets
from ..scale_paths.kernel import mixture
from .kernel import common, gate


@njit(cache=True)
def score(grad,mass,radix,ridge,penalty,prior,power,integrated):
    """Propose one level. Average its two evidences or sum positive gains."""
    local = 0.
    for a in range(0,len(mass),radix):
        g,h = grad[a:a+radix],mass[a:a+radix]
        if integrated:
            _,z,on = mixture(g,h,ridge,power)
            if on:
                local += gate(z,prior)[1]
        else:
            gain,df = conditional_gain(g,h,ridge)
            local += .5*max(0.,gain-penalty*df)
    if integrated:
        _,z,on = common(grad,mass,radix,ridge,power)
        if not on:
            return 0.
        shared = gate(z,prior)[1]
        return max(local,shared)+log1p(exp(-abs(shared-local)))-log(2.)
    return local


@njit(cache=True)
def grow(probes,sizes,tests,masks,cap,g,h,fanout,ridge,penalty,prior,power,integrated):
    width,length = 1,0
    for b in fanout:
        length += width
        width *= b
    nodes = np.zeros((length,5),np.int32)
    routes = np.zeros((length,int(max(31,sizes.max()))),np.uint8)
    ids = np.zeros(len(g),np.int64)
    used,offset,width,depth = 0,0,1,0
    for count in fanout:
        best,win = 0.,-1
        for j in range(len(probes)):
            if popcount(used|masks[j])>cap:
                continue
            size = sizes[j]
            gg,hh = np.zeros(size),np.zeros(size)
            for i in range(len(ids)):
                b = probes[j,i]
                gg[b] += g[i]
                hh[b] += h[i]
            categorical = 2<=tests[j,0]<=4 or (tests[j,0]==1 and size<=24)
            route = _buckets(gg,hh,count,ridge,categorical)
            if route.max()==0:
                continue
            grad,mass = np.zeros(width*count),np.zeros(width*count)
            for i in range(len(ids)):
                pos = ids[i]*count+route[probes[j,i]]
                grad[pos] += g[i]
                mass[pos] += h[i]
            q = score(grad,mass,count,ridge,penalty,prior,power,integrated)
            if q>best:
                best,win = q,j
                routes[offset] = 0
                routes[offset,:size] = route
        if win<0:
            break
        used |= masks[win]
        for k in range(width):
            nodes[offset+k] = tests[win]
            routes[offset+k] = routes[offset]
        for i in range(len(ids)):
            ids[i] = ids[i]*count+routes[offset,probes[win,i]]
        offset += width
        width *= count
        depth += 1
    return nodes[:offset].copy(),routes[:offset].copy(),fanout[:depth].copy()
