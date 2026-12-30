"""Shared pairs with a penalty for changing a partition inside a parent."""
import math
import numpy as np
from ..direction_kernel import njit
from ..canopy_paths.kernel import _add,_totals
from ..pooled_paths.kernel import _divide,_choice,EPS
from ..shared_paths.kernel import _axes,_score,_right

# All unordered non-constant partitions of the four cells.
# A pair template is one of the first five. Indices 5,6 use A alone or B alone.
MASKS = (1,2,4,8,6,12,10)


@njit(inline="always")
def _envelope(c0,c1,c2,c3,x,a,b,tau):
    """Hamming distance modulo a global exchange of the two branches.

    Distinct corners cost two edits. Any corner to any balanced cut costs
    one. Two different balanced cuts cost two. The common terms below are
    shared by all four corner templates. Zero represents stopping.
    """
    corners = max(c0,c1,c2,c3)
    balanced = max(x,a,b)
    outside = max(0.,corners-2*tau,balanced-tau)
    return (max(c0,outside),max(c1,outside),max(c2,outside),max(c3,outside),
            max(x,corners-tau,balanced-2*tau))


@njit(inline="always")
def _edits(i,j):
    if i==j:
        return 0
    return 2 if (i<4)==(j<4) else 1


@njit(cache=True)
def _local(x,rows,lo,hi,a,t,b,v,template,grad,hess,g,h,reg,minimum,tau):
    # Recompute only the winning candidate. Resolve ties toward the
    # template, then in mask order. A nonpositive net parent stops.
    chosen = template
    best = _right(x,rows,lo,hi,a,t,b,v,MASKS[template],grad,hess,g,h,reg,minimum)
    if tau>=0.:
        for i in range(7):
            if i==template:
                continue
            q = _right(x,rows,lo,hi,a,t,b,v,MASKS[i],grad,hess,g,h,reg,minimum)
            excess = q-tau*_edits(i,template)
            if excess>best+EPS:
                best,chosen = excess,i
    return chosen,best>0.


@njit(cache=True)
def _pairs(x,rows,lo,hi,a,t,grad,hess,g,h,reg,minimum,sizes,hist,net,adopt):
    """One histogram pass per parent for all possible partner cuts."""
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
            if adopt>=0.:
                single = _score(l+r,x0+x1,y0+y1,n,g,h,reg,minimum)
                vals = _envelope(a0,a1,a2,a3,a4,base,single,adopt)
            else:
                vals = (a0,a1,a2,a3,a4)
            for code in range(5):
                net[j,u,code] += vals[code]


@njit(cache=True)
def grow(x,sizes,y,raw,rules,values,reg,minimum,rate,mode,fee,adopt,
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
        template = -1
        if x.shape[1]>1:
            net.fill(0.)
            for i in range(active):
                k,lo,hi = queue[here,i]
                g,h = totals[i,0],totals[i,1]
                _pairs(x,rows,lo,hi,a,t,grad,hess,g,h,reg,minimum,sizes,hist,net,adopt)
            if mode==1:
                net[:,:,4] = 0.
            elif mode==2:
                net[:,:,:4] = 0.
            win = np.argmax(net)
            partner,u,code = (win//5)//bins,(win//5)%bins,win%5
            objective = net[partner,u,code]-fee
            if objective>best+EPS:
                template = code
                b,v,mask = partner,u,MASKS[template]
                target = objective
        levels[layer,0],levels[layer,1],levels[layer,2] = active,a,t
        levels[layer,3],levels[layer,4],levels[layer,5] = b,v,mask
        levels[layer,6],levels[layer,7] = best,target
        used,paired,next_count = 0,0,0
        gain = -price if template>=0 else 0.
        for i in range(active):
            k,lo,hi = queue[here,i]
            g,h = totals[i,0],totals[i,1]
            left,lt,col,cut,selected = a,t,a,t,12
            if template>=0:
                local,ok = _local(x,rows,lo,hi,a,t,b,v,template,grad,hess,g,h,reg,minimum,adopt)
                if local<5:
                    col,cut,selected = b,v,MASKS[local]
                elif local==6:
                    left,lt,col,cut = b,v,b,v
                if ok:
                    edits = _edits(local,template)
                    levels[layer,11] += int(edits>0)
                    levels[layer,12] += edits
                    levels[layer,13] += int(local==6)
                    levels[layer,14] += int(local<5 and edits>0)
                    gain -= edits*max(0.,adopt)
            else:
                ok = best>EPS and _choice(x,rows,lo,hi,g,h,reg,minimum,0.,0.,a,t,0.,grad,hess)
            if not ok:
                for j in range(lo,hi):
                    raw[rows[j]] += values[k]
                continue
            mid,gr,hr = _divide(x,rows,lo,hi,left,lt,col,cut,selected,grad,hess)
            if min(mid-lo,hi-mid)<minimum:
                raise ArithmeticError("Tree partition disagrees with histogram")
            s = hr/h
            z = gr-s*g
            d = reg+hr*(1.-s)
            jump = z/d
            gain += z*jump
            used += 1
            if selected!=12:
                paired += 1
            rules[k,0],rules[k,1],rules[k,2] = left,lt,col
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
