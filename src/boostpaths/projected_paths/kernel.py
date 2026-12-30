"""Transfer effects across different code-to-branch maps.

The latent basis is a partition of the pre-routing code. Its H-orthogonal
projection onto a level is E_h[basis | child] - E_h[basis | parent].
"""
from math import log
import numpy as np
from ..direction_kernel import njit
from ..fork_kernel import code
from ..branch_table import _buckets
from ..scale_paths.kernel import mixture
from ..prefix_paths.kernel import gate, common, _solve


@njit(cache=True)
def project(hist,grad,radix,ridge,power):
    """hist[i,t] is the Hessian mass of address i and latent label t."""
    n,k = hist.shape
    basis = np.zeros_like(hist)
    c = np.zeros((k,k))
    b = np.zeros(k)
    total = np.zeros(k)
    active = False
    for start in range(0,n,radix):
        total[:] = 0.
        for j in range(start,start+radix):
            total += hist[j]
        parent = total.sum()
        if parent<=0.:
            continue
        for j in range(start,start+radix):
            mass = hist[j].sum()
            if mass<=0.:
                continue
            for t in range(k):
                u = hist[j,t]/mass - total[t]/parent
                basis[j,t] = u
                b[t] += grad[j]*u
                for l in range(t+1):
                    c[t,l] += mass*u*basis[j,l]
                active = active or abs(u)>1.e-14
    if not active:
        return np.zeros(n),0.,False
    coef,z = _solve(c,b,ridge,power)
    return basis@coef,z,True


@njit(cache=True)
def proposals(grid,sizes,coords,nodes,fan,ids,g,h,draw,basis):
    """Sufficient statistics for the projected levels. One test per level."""
    length,leaves = 0,1
    for r in fan:
        length += leaves
        leaves *= r
    width,offset = 1,0
    hist = np.zeros((length+leaves,16))
    dims = np.zeros(len(fan),np.int64)
    for j in range(len(fan)):
        radix = fan[j]
        leaves //= radix
        found = -1
        for u in range(offset,offset+width):
            if nodes[u,0]:
                if found>=0 and np.any(nodes[found]!=nodes[u]):
                    raise ValueError("Multiple tests per level")
                found = u
        if found<0:
            raise ValueError("Empty level")
        test = nodes[found]
        kind = test[0]
        if kind==1:
            size = sizes[test[1]]
        elif kind==3:
            size = 8
        elif kind<=4:
            size = 16
        else:
            size = 31
        if basis==1:
            k = min(16,size)
            mapping = np.arange(size)*k//size
        else:
            gg,hh = np.zeros(size),np.zeros(size)
            for i in draw:
                raw = code(grid,coords,test,i)
                gg[raw] += g[i]
                hh[raw] += h[i]
            categorical = 2<=kind<=4 or (kind==1 and size<=24)
            # The two supported profiles both use a ridge of four.
            mapping = _buckets(gg,hh,radix,4.,categorical).astype(np.int64)
            k = mapping.max()+1
        dims[j] = k
        offset += width
        for i in range(len(g)):
            row = offset+ids[i]//leaves
            hist[row,mapping[code(grid,coords,test,i)]] += h[i]
        width *= radix
    return hist,dims


@njit(cache=True)
def integrate(ids,fan,g,h,ridge,power,prior,hist,dims,ordinal,free):
    """Sum over all common/local sequences (at most 16), caching local forests.

    A common level starts a fresh local forest below it. A contiguous run of
    local levels uses the usual nested pruning. Stop at the next common level.
    """
    depth = len(fan)
    off = np.zeros(depth+2,np.int64)
    off[1] = 1
    for j in range(depth):
        off[j+2] = off[j+1]+fan[j]*(off[j+1]-off[j])
    size,last = off[depth+1],off[depth]
    grad,mass = np.zeros(size),np.zeros(size)
    for i in range(len(ids)):
        grad[last+ids[i]] += g[i]
        mass[last+ids[i]] += h[i]
    active = np.zeros(last,np.bool_)
    local,pooled = np.zeros(size),np.zeros(size)
    logz = np.zeros((depth+1,size))
    retain = np.ones((depth+1,last))
    level = np.zeros(depth)
    shared = np.zeros(depth)
    for j in range(depth-1,-1,-1):
        r,start,end = fan[j],off[j+1],off[j+2]
        for k in range(off[j],start):
            a = start+(k-off[j])*r
            for c in range(a,a+r):
                grad[k] += grad[c]
                mass[k] += mass[c]
            v,z,on = mixture(grad[a:a+r],mass[a:a+r],ridge,power)
            active[k] = on
            local[a:a+r] = v
            for stop in range(j+1,depth+1):
                children = logz[stop,a:a+r].sum()
                if on:
                    retain[stop,k],logz[stop,k] = gate(z+children,prior)
                else:
                    logz[stop,k] = children
        if ordinal:
            v,z,on = common(grad[start:end],mass[start:end],r,ridge,power)
        else:
            v,z,on = project(hist[start:end,:dims[j]],grad[start:end],r,ridge,power)
        if on:
            shared[j],level[j] = gate(z,prior)
            pooled[start:end] = v

    # Bit j = 1 means that level j is common. In prefix mode the only
    # allowed patterns are 0, 1, 3, 7, ... . Empty tree has one pattern.
    count = (1<<depth) if free else depth+1
    logw = np.zeros(count)
    # Store, for every local segment, its exclusive right boundary.
    stop_at = np.zeros((count,depth),np.int64)
    for m in range(count):
        mask = m if free else (1<<m)-1
        stop = depth
        for j in range(depth-1,-1,-1):
            if mask & (1<<j):
                stop = j
                logw[m] += level[j]
            elif j==0 or mask & (1<<(j-1)):
                logw[m] += logz[stop,off[j]:off[j+1]].sum()
            stop_at[m,j] = stop
    top = logw.max()
    w = np.exp(logw-top)
    total = w.sum()
    w /= total
    evidence = top+log(total/count)
    # Marginal probability of a shared level, or of a new local segment
    # beginning at j and ending at stop. These suffice for all node means.
    joint = np.zeros((depth,depth+1))
    for m in range(count):
        for j in range(depth):
            stop = stop_at[m,j]
            if j==stop or j==0 or stop_at[m,j-1]==j-1:
                joint[j,stop] += w[m]
    survive = np.zeros((depth+1,size))
    probs = np.zeros(last)
    prob_common = np.zeros(depth)
    step = np.empty(size)
    step[0] = power*grad[0]/(ridge+power*mass[0])
    for j in range(depth):
        prob_common[j] = joint[j,j]
        take = joint[j,j]*shared[j]
        for k in range(off[j],off[j+1]):
            r = fan[j]
            a = off[j+1]+(k-off[j])*r
            use = 0.
            for stop in range(j+1,depth+1):
                v0 = (joint[j,stop]+survive[stop,k])*retain[stop,k]
                use += v0
                survive[stop,a:a+r] = v0
            probs[k] = use+take
            for c in range(a,a+r):
                step[c] = step[k]+use*local[c]+take*pooled[c]
    return step[last:].copy(),probs,active,evidence,prob_common,w
