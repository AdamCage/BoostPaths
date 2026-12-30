"""Streaming shared-cut search. At most one extra Boolean rule is bought per level."""
import math
import numpy as np
from ..direction_kernel import njit
from ..canopy_paths.kernel import _add,_totals
from ..pooled_paths.kernel import _divide,_choice,EPS


@njit(cache=True)
def _axes(hist,sizes,n,g,h,reg,minimum,scores):
    """Match the summation order of the uncoupled common rule in 248."""
    for j in range(len(sizes)):
        m,s,r = 0,0.,0.
        for t in range(sizes[j]):
            m += int(hist[j,t,0])
            s += hist[j,t,1]
            r += hist[j,t,2]
            if n-m<minimum:
                break
            if m<minimum or r<=EPS or h-r<=EPS:
                continue
            z = g*(r/h)-s
            denom = reg+r*((h-r)/h)
            scores[j,t] += z*z/denom


@njit(inline="always")
def _score(m,s,r,n,g,h,reg,minimum):
    if min(m,n-m)<minimum or min(r,h-r)<=EPS:
        return 0.
    z = s-g*(r/h)
    return z*z/(reg+r*((h-r)/h))


@njit(cache=True)
def _pairs(x,rows,lo,hi,a,t,grad,hess,g,h,reg,minimum,sizes,hist,net,adopt):
    """Score each distinct 2-by-2 partition across this parent's partner grid.

    Negative adopt requests compulsory replacement (with stopping allowed).
    Otherwise net records the excess over the parent's independent anchor score.
    """
    hist.fill(0.)
    n = hi-lo
    n1,g1,h1 = 0,0.,0.
    for k in range(lo,hi):
        i = rows[k]
        side = int(x[i,a]>t)
        if side:
            n1 += 1
            g1 += grad[i]
            h1 += hess[i]
        for j in range(x.shape[1]):
            u = x[i,j]
            hist[side,j,u,0] += 1.
            hist[side,j,u,1] += grad[i]
            hist[side,j,u,2] += hess[i]
    n0,g0,h0 = n-n1,g-g1,h-h1
    base = _score(n1,g1,h1,n,g,h,reg,minimum)
    cutoff = base+adopt if adopt>=0. else 0.
    for j in range(len(sizes)):
        if j==a:
            continue
        l,r,x0,x1,y0,y1 = 0,0,0.,0.,0.,0.
        for u in range(sizes[j]):
            l += int(hist[0,j,u,0])
            x0 += hist[0,j,u,1]
            y0 += hist[0,j,u,2]
            r += int(hist[1,j,u,0])
            x1 += hist[1,j,u,1]
            y1 += hist[1,j,u,2]
            # Do not skip empty stretches. A different parent can use a cut there.
            a0 = _score(l,x0,y0,n,g,h,reg,minimum)
            a1 = _score(n0-l,g0-x0,h0-y0,n,g,h,reg,minimum)
            a2 = _score(r,x1,y1,n,g,h,reg,minimum)
            a3 = _score(n1-r,g1-x1,h1-y1,n,g,h,reg,minimum)
            a4 = _score(n0-l+r,g0-x0+x1,h0-y0+y1,n,g,h,reg,minimum)
            net[j,u,0] += max(0.,a0-cutoff)
            net[j,u,1] += max(0.,a1-cutoff)
            net[j,u,2] += max(0.,a2-cutoff)
            net[j,u,3] += max(0.,a3-cutoff)
            net[j,u,4] += max(0.,a4-cutoff)
    return base


@njit(cache=True)
def _right(x,rows,lo,hi,a,t,b,v,mask,grad,hess,g,h,reg,minimum):
    n,s,w = 0,0.,0.
    for k in range(lo,hi):
        i = rows[k]
        if (mask>>(2*int(x[i,a]>t)+int(x[i,b]>v)))&1:
            n += 1
            s += grad[i]
            w += hess[i]
    return _score(n,s,w,hi-lo,g,h,reg,minimum)


@njit(cache=True)
def _scout(x,grad,hess,g,h,reg,minimum,hist,sizes):
    """One near-balanced cut per nonconstant column, at most 64 columns.

    Updating pair intersections among active bits avoids an n by p by p
    temporary. Recover XOR by inclusion/exclusion of the two margins.
    """
    n,p = x.shape
    cuts = np.zeros(p,np.int64)
    gap = np.full(p,n+1)
    for j in range(p):
        seen = 0
        for t in range(sizes[j]):
            seen += int(hist[j,t,0])
            d = abs(2*seen-n)
            if d<gap[j]:
                cuts[j],gap[j] = t,d
    cols = np.argsort(gap,kind="mergesort")
    width = min(p,64)
    while width and gap[cols[width-1]]>=n:
        width -= 1
    best,first,second = 0.,0,0
    if width<2:
        return best,0,0,0,0
    data = np.zeros((width,width,3))
    present = np.empty(width,np.int64)
    for i in range(n):
        k = 0
        for b in range(width):
            j = cols[b]
            if x[i,j]>cuts[j]:
                present[k] = b
                k += 1
                for pos in range(k):
                    a = present[pos]
                    data[a,b,0] += 1.
                    data[a,b,1] += grad[i]
                    data[a,b,2] += hess[i]
    for a in range(width):
        for b in range(a+1,width):
            m = int(data[a,a,0]+data[b,b,0]-2.*data[a,b,0])
            s = data[a,a,1]+data[b,b,1]-2.*data[a,b,1]
            r = data[a,a,2]+data[b,b,2]-2.*data[a,b,2]
            q = _score(m,s,r,n,g,h,reg,minimum)
            if q>best+EPS:
                best,first,second = q,cols[a],cols[b]
    return best,first,cuts[first],second,cuts[second]


@njit(cache=True)
def grow(x,sizes,y,raw,rules,values,reg,minimum,rate,mode,fee,adopt,scout,scout_fee,
         workspace,levels,depth,prior,stabilizer):
    hist,axis,net,queue,totals = workspace
    n = len(y)
    rows = np.arange(n)
    grad,hess = np.empty(n),np.empty(n)
    for i in range(n):
        e = math.exp(-abs(raw[i]))
        p = (1. if raw[i]>=0. else e)/(1.+e)
        grad[i],hess[i] = y[i]-p,e/((1.+e)*(1.+e))
        if stabilizer>0.:
            grad[i] -= stabilizer*(raw[i]-prior)
            hess[i] += stabilizer
    queue[0,0,0],queue[0,0,1],queue[0,0,2] = 0,0,n
    active = 1
    bins = axis.shape[1]
    codes = (1,2,4,8,6)
    for layer in range(depth):
        if not active:
            break
        here,after = layer%2,1-layer%2
        axis.fill(0.)
        for i in range(active):
            k,lo,hi = queue[here,i]
            hist[0].fill(0.)
            _add(hist[0],x,grad,hess,rows,lo,hi,1)
            g,h = _totals(hist[0])
            totals[i,0],totals[i,1] = g,h
            if layer==0:
                values[0] = rate*g/(h+reg)
            _axes(hist[0],sizes,hi-lo,g,h,reg,minimum,axis)
        idx = np.argmax(axis)
        a,t = idx//bins,idx%bins
        best = axis[a,t]
        b,v,mask = a,t,12
        target = best
        price = fee
        direct = False
        if mode and x.shape[1]>1:
            if scout and layer==0:
                offer0,a0,t0,b0,v0 = _scout(x,grad,hess,g,h,reg,minimum,hist[0],sizes)
                offer0 -= scout_fee+max(0.,adopt)
            net.fill(0.)
            for i in range(active):
                k,lo,hi = queue[here,i]
                g,h = totals[i,0],totals[i,1]
                totals[i,2] = _pairs(x,rows,lo,hi,a,t,grad,hess,g,h,reg,minimum,sizes,hist,net,adopt)
            win = np.argmax(net)
            partner,u,code = (win//5)//bins,(win//5)%bins,win%5
            objective = net[partner,u,code]-fee+(best if adopt>=0. else 0.)
            if objective>best+EPS:
                b,v,mask = partner,u,codes[code]
                target = objective
            if scout and layer==0 and offer0>target+EPS:
                a,t,b,v,mask = a0,t0,b0,v0,6
                target,price,direct = offer0,scout_fee,True
        levels[layer,0],levels[layer,1],levels[layer,2] = active,a,t
        levels[layer,3],levels[layer,4],levels[layer,5] = b,v,mask
        levels[layer,6],levels[layer,7] = best,target
        used,paired,next_count = 0,0,0
        levels[layer,11] = int(direct)
        gain = -price if mask!=12 else 0.
        for i in range(active):
            k,lo,hi = queue[here,i]
            g,h = totals[i,0],totals[i,1]
            col,cut,selected = a,t,12
            if mask!=12:
                offer = _right(x,rows,lo,hi,a,t,b,v,mask,grad,hess,g,h,reg,minimum)
                if direct or adopt<0. or offer>totals[i,2]+adopt:
                    col,cut,selected = b,v,mask
                    ok = offer>0.
                else:
                    ok = totals[i,2]>0.
            else:
                ok = best>EPS and _choice(x,rows,lo,hi,g,h,reg,minimum,0.,0.,a,t,0.,grad,hess)
            if not ok:
                for j in range(lo,hi):
                    raw[rows[j]] += values[k]
                continue
            mid,gr,hr = _divide(x,rows,lo,hi,a,t,col,cut,selected,grad,hess)
            if min(mid-lo,hi-mid)<minimum:
                raise ArithmeticError("Tree partition disagrees with histogram")
            s = hr/h
            z = gr-s*g
            d = reg+hr*(1.-s)
            jump = z/d
            gain += z*jump
            used += 1
            if selected!=12:
                gain -= max(adopt,0.)
                paired += 1
            rules[k,0],rules[k,1],rules[k,2] = a,t,col
            rules[k,3],rules[k,4] = cut,selected
            for side in range(2):
                start,stop = (lo,mid) if side==0 else (mid,hi)
                child = 2*k+1+side
                values[child] = values[k]+rate*(side-s)*jump
                if layer+1<depth and stop-start>=2*minimum:
                    queue[after,next_count,0] = child
                    queue[after,next_count,1] = start
                    queue[after,next_count,2] = stop
                    next_count += 1
                else:
                    for j in range(start,stop):
                        raw[rows[j]] += values[child]
        levels[layer,8],levels[layer,9],levels[layer,10] = used,paired,gain
        if not math.isfinite(gain) or abs(gain-target)>1.e-7*(1.+abs(gain)):
            raise ArithmeticError("Deployed rule differs from shared search")
        active = next_count
