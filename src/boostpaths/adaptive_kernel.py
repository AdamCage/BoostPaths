"""Hessian-orthogonal refinement of a shared binary partition."""
import numpy as np

from .direction_kernel import njit
from .geometry_kernel import _scalar


@njit(cache=True)
def mapped(z, kind, arity, cols, weights):
    out = np.empty((len(z),len(kind)))
    for j in range(len(kind)):
        for r in range(len(z)):
            out[r,j] = _scalar(kind[j], z[r], cols[j], weights[j], arity[j])
    return out


@njit(cache=True)
def moments(gl, hl, gr, hr):
    """Gradient and curvature of the parent-centered child contrast."""
    if hl <= 0. or hr <= 0.:
        return 0., 0.
    return (hl*gr-hr*gl)/(hl+hr), hl*hr/(hl+hr)


@njit(cache=True)
def _leaders(x, counts, ids, width, candidates, a, g, h, ridge, used, budget, cols, arity):
    # Search all quantile thresholds for every selected scalar map.
    total = np.zeros((width,2))
    hist = np.empty((int(counts.max())+1,width,2))
    left = np.empty((width,2))
    for i in a:
        total[ids[i],0] += g[i]
        total[ids[i],1] += h[i]
    best = np.full(2,-1.)
    result = np.full((2,2),-1,np.int64)
    for j in candidates:
        n = 0
        for k in range(arity[j]):
            n += int(not used[cols[j,k]])
        if n>budget or not counts[j]:
            continue
        size = counts[j]
        hist[:size+1,:,:] = 0.
        for i in a:
            b = x[j,i]
            hist[b,ids[i],0] += g[i]
            hist[b,ids[i],1] += h[i]
        left[:,:] = 0.
        group = int(arity[j]>1)
        for t in range(size):
            score = 0.
            split = False
            for k in range(width):
                left[k,0] += hist[t,k,0]
                left[k,1] += hist[t,k,1]
                gl,hl = left[k,0],left[k,1]
                gr,hr = total[k,0]-gl,total[k,1]-hl
                if hl>1e-10 and hr>1e-10:
                    u,v = moments(gl,hl,gr,hr)
                    score += u*u/(v+ridge)
                    split = True
            if split and score>best[group]:
                best[group] = score
                result[group,0],result[group,1] = j,t
    return result


@njit(cache=True)
def _check(x, ids, width, j, t, a, b, g, h, ridge, guard, shrink):
    """Check a structure on B. Return pooled increments for its two children."""
    state = np.zeros((2,width,4))
    for block in range(2):
        rows = a if block==0 else b
        for i in rows:
            side = 2*int(x[j,i]>t)
            state[block,ids[i],side] += g[i]
            state[block,ids[i],side+1] += h[i]
    inc = np.zeros(2*width)
    alignment,energy = 0.,0.
    for k in range(width):
        al,ah,ar,aw = state[0,k]
        bl,bh,br,bw = state[1,k]
        u,v = moments(al,ah,ar,aw)
        c = min(8., max(-8.,u/(v+ridge)))
        if guard:
            u,v = moments(bl,bh,br,bw)
        alignment += u*c
        energy += v*c*c
        gl,hl,gr,hr = al+bl,ah+bh,ar+br,aw+bw
        u,v = moments(gl,hl,gr,hr)
        if v>0.:
            c = min(8.,max(-8.,u/(v+ridge)))
            inc[2*k] = -c*hr/(hl+hr)
            inc[2*k+1] = c*hl/(hl+hr)
    factor = 1.-shrink*(1.-max(0.,min(1.,alignment/(1.+energy))))
    return alignment-.5*energy, factor, inc*factor


@njit(cache=True)
def _advance(ids,x,j,t,rows):
    for i in rows:
        ids[i] = 2*ids[i]+int(x[j,i]>t)


@njit(cache=True)
def refine(x, counts, features, a, b, g, h, ridge, depth, penalty, guard,
           shrink, cols, arity, pair, support):
    ids = np.zeros(len(g),np.int32)
    used = np.zeros(x.shape[0],np.bool_)
    chosen = np.empty((depth,2),np.int64)
    stats = np.empty((depth,4))
    left = support
    values = np.zeros(1<<depth)
    score,mass = 0.,ridge
    for i in a:
        score += g[i]
        mass += h[i]
    for i in b:
        score += g[i]
        mass += h[i]
    values[0] = score/mass
    take_pair = False
    done = 0
    for level in range(depth):
        width = 1<<level
        axis,multi = -np.inf,-np.inf
        if take_pair and level==1:
            j,t = pair[1],0
            gain,factor,delta = _check(x,ids,width,j,t,a,b,g,h,ridge,guard,shrink)
        else:
            leaders = _leaders(x,counts,ids,width,features,a,g,h,ridge,used,left,cols,arity)
            j,t = -1,-1
            gain,factor = -np.inf,0.
            delta = np.empty(2*width)
            for family in range(2):
                v,w = leaders[family]
                if v<0:
                    continue
                z,k,change = _check(x,ids,width,v,w,a,b,g,h,ridge,guard,shrink)
                z -= penalty*(arity[v]-1)
                if family==0:
                    axis = z
                else:
                    multi = z
                if z>gain:
                    gain,j,t,factor,delta = z,v,w,k,change
            if level==0 and depth>=2 and len(pair)==2:
                p,q = pair
                first,k,d = _check(x,ids,1,p,0,a,b,g,h,ridge,guard,shrink)
                child = ids.copy()
                _advance(child,x,p,0,a)
                _advance(child,x,p,0,b)
                second,_,_ = _check(x,child,2,q,0,a,b,g,h,ridge,guard,shrink)
                both = first+second-penalty*(arity[p]+arity[q])
                if both>gain:
                    j,t,factor,delta,gain = p,0,k,d,both
                    take_pair = True
            if j<0:
                break
        for k in range(arity[j]):
            col = cols[j,k]
            if not used[col]:
                used[col] = True
                left -= 1
        chosen[level,0],chosen[level,1] = j,t
        stats[level,0],stats[level,1] = axis,multi
        stats[level,2],stats[level,3] = gain,factor
        # Expand in descending address order, so no parent is overwritten before use.
        for k in range(width-1,-1,-1):
            old = values[k]
            values[2*k+1] = old+delta[2*k+1]
            values[2*k] = old+delta[2*k]
        _advance(ids,x,j,t,a)
        _advance(ids,x,j,t,b)
        done += 1
    return chosen[:done].copy(),np.clip(values[:1<<done],-4.,4.),stats[:done].copy(),take_pair


@njit(cache=True)
def predict(z,kind,arity,cols,weights,cuts,values):
    f = np.empty(len(z))
    for i in range(len(z)):
        cell = 0
        for j in range(len(kind)):
            value = _scalar(kind[j],z[i],cols[j],weights[j],arity[j])
            cell = 2*cell+int(value>cuts[j])
        f[i] = values[cell]
    return f


@njit(cache=True)
def attribute(out,z,ref,groups,kind,arity,cols,weights,cuts,values,fractions):
    """Exact grouped Shapley values by the game on the union of active fields."""
    players = np.empty(8,np.int64)
    position = np.empty((len(kind),4),np.int64)
    count = 0
    for j in range(len(kind)):
        for k in range(arity[j]):
            field = groups[cols[j,k]]
            u = 0
            while u<count and players[u]!=field:
                u += 1
            if u==count:
                if count==8:
                    raise ValueError("Exceeded eight input fields")
                players[count] = field
                count += 1
            position[j,k] = u
    scratch = ref.copy()
    f = np.empty(1<<count)
    for i in range(len(z)):
        for mask in range(1<<count):
            cell = 0
            for j in range(len(kind)):
                for k in range(arity[j]):
                    c = cols[j,k]
                    scratch[c] = z[i,c] if mask&(1<<position[j,k]) else ref[c]
                v = _scalar(kind[j],scratch,cols[j],weights[j],arity[j])
                cell = 2*cell+int(v>cuts[j])
            f[mask] = values[cell]
        for mask in range((1<<count)-1):
            size = 0
            for j in range(count):
                size += int((mask&(1<<j))!=0)
            for j in range(count):
                if not mask&(1<<j):
                    out[i,players[j]] += fractions[count,size]*(f[mask|(1<<j)]-f[mask])
