"""Greedy thresholds with an optional competing two-bit block at each depth."""
import numpy as np
from ..direction_kernel import njit


@njit(cache=True)
def _axis(x,sizes,cols,rows,ids,width,g,h,ridge):
    """Sum regularized leaf scores over the current partition."""
    best,col,cut = -1.,-1,-1
    total = np.zeros((width,2))
    for i in range(len(rows)):
        total[ids[i],0] += g[i]
        total[ids[i],1] += h[i]
    hist = np.empty((int(sizes.max()),width,2))
    accum = np.empty((width,2))
    for j in cols:
        k = sizes[j]
        hist[:k] = 0.
        accum[:] = 0.
        for i in range(len(rows)):
            b,c = x[j,rows[i]],ids[i]
            hist[b,c,0] += g[i]
            hist[b,c,1] += h[i]
        for b in range(k-1):
            score = 0.
            split = False
            for c in range(width):
                accum[c,0] += hist[b,c,0]
                accum[c,1] += hist[b,c,1]
                a,u = accum[c,0],accum[c,1]
                d,v = total[c,0]-a,max(0.,total[c,1]-u)
                score += a*a/(ridge+u)+d*d/(ridge+v)
                if min(u,v)>1.e-10:
                    split = True
            if split and score>best+1.e-12:
                best,col,cut = score,j,b
    return best,col,cut


@njit(cache=True)
def _append(x,rows,ids,col,cut):
    out = np.empty_like(ids)
    for i in range(len(rows)):
        out[i] = 2*ids[i]+(1 if x[col,rows[i]]>cut else 0)
    return out


@njit(cache=True)
def _joint(x,sizes,cols,rows,ids,width,g,h,ridge,anchors,base):
    """Evaluate coarse crosses without any marginal-score filter."""
    p = min(8,len(cols))
    bits = np.empty((p,len(rows)),np.uint8)
    cuts = np.empty(p,np.int64)
    for j in range(p):
        col = cols[j]
        cut = min(sizes[col]-2,max(0,int(sizes[col]*anchors[j]) - 1))
        cuts[j] = cut
        for i in range(len(rows)):
            bits[j,i] = x[col,rows[i]]>cut
    hist = np.empty((4*width,2))
    best,a,b = base,-1,-1
    for j in range(p):
        for k in range(j+1,p):
            hist[:] = 0.
            for i in range(len(rows)):
                c = 4*ids[i]+2*bits[j,i]+bits[k,i]
                hist[c,0] += g[i]
                hist[c,1] += h[i]
            score = 0.
            feasible = False
            for c in range(width):
                occupied = 0
                for d in range(4*c,4*c+4):
                    score += hist[d,0]**2/(ridge+hist[d,1])
                    if hist[d,1]>0.:
                        occupied += 1
                if occupied==4:
                    feasible = True
            if feasible and score>best+1.e-10:
                best,a,b = score,j,k
    if a<0:
        return -1,-1,-1,-1
    # Keep one bit fixed, sweep all thresholds of the other one.
    j,k = cols[a],cols[b]
    u,v = cuts[a],cuts[b]
    single = np.empty(1,np.int64)
    for order in range(2):
        single[0] = j
        score,_,threshold = _axis(x,sizes,single,rows,_append(x,rows,ids,k,v),
                                  2*width,g,h,ridge)
        if score>best+1.e-10:
            u,best = threshold,score
        j,k,u,v = k,j,v,u
    return j,u,k,v


@njit(cache=True)
def grow(x,sizes,cols,rows,g,h,ridge,anchors,joint):
    """g, h are proposal-row vectors. A global partition is shared within a level."""
    ids = np.zeros(len(rows),np.int64)
    fields,cuts = np.empty(6,np.int64),np.empty(6,np.int64)
    depth,changes = 0,0
    for block in range(3):
        width = 1<<depth
        _,j,u = _axis(x,sizes,cols,rows,ids,width,g,h,ridge)
        if j<0:
            break
        left = _append(x,rows,ids,j,u)
        base,k,v = _axis(x,sizes,cols,rows,left,width*2,g,h,ridge)
        if joint and k>=0 and len(cols)>=2:
            a,r,b,s = _joint(x,sizes,cols,rows,ids,width,g,h,ridge,anchors[block],base)
            if a>=0:
                j,u,k,v = a,r,b,s
                left = _append(x,rows,ids,j,u)
                changes += 1
        fields[depth],cuts[depth] = j,u
        depth += 1
        if k<0:
            break
        fields[depth],cuts[depth] = k,v
        depth += 1
        ids = _append(x,rows,left,k,v)
    return fields[:depth].copy(),cuts[:depth].copy(),changes


@njit(cache=True)
def accumulate(x,cols,cuts,g,h):
    ids = np.zeros(x.shape[1],np.int64)
    for t in range(len(cols)):
        for i in range(len(ids)):
            ids[i] = 2*ids[i]+(1 if x[cols[t],i]>cuts[t] else 0)
    grad,mass = np.zeros(1<<len(cols)),np.zeros(1<<len(cols))
    for i,c in enumerate(ids):
        grad[c] += g[i]
        mass[c] += h[i]
    return ids,grad,mass
