"""Specialized shared corner search. Reuse unchanged side scores across empty bins."""
import math
import numpy as np
from ..direction_kernel import njit
from ..canopy_paths.kernel import _add,_totals
from ..pooled_paths.kernel import _divide,_choice,EPS
from ..shared_paths.kernel import _axes,_score,_right

MASKS = (1,2,4,8)


@njit(cache=True)
def _corners(x,rows,lo,hi,a,t,grad,hess,g,h,reg,minimum,sizes,hist,net):
    """Score only changes of the one side used by a given corner.

    A and B have cell address 2*A+B. For fixed A-side s both corners
    are functions only of its histogram and the parent totals. Inside a
    stretch empty on s the two gains persist even if the other side
    changes. Add persisted scores at every threshold in parent order.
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
    base0 = _score(n0,g0,h0,n,g,h,reg,minimum)
    base1 = _score(n1,g1,h1,n,g,h,reg,minimum)
    for j in range(len(sizes)):
        if j==a:
            continue
        l,r,x0,x1,y0,y1 = 0,0,0.,0.,0.,0.
        q0,q1,q2,q3 = 0.,base0,0.,base1
        for u in range(sizes[j]):
            if hist[0,j,u,0] and n0>=minimum:
                l += int(hist[0,j,u,0])
                x0 += hist[0,j,u,1]
                y0 += hist[0,j,u,2]
                q0 = _score(l,x0,y0,n,g,h,reg,minimum)
                q1 = _score(n0-l,g0-x0,h0-y0,n,g,h,reg,minimum)
            if hist[1,j,u,0] and n1>=minimum:
                r += int(hist[1,j,u,0])
                x1 += hist[1,j,u,1]
                y1 += hist[1,j,u,2]
                q2 = _score(r,x1,y1,n,g,h,reg,minimum)
                q3 = _score(n1-r,g1-x1,h1-y1,n,g,h,reg,minimum)
            net[j,u,0] += q0
            net[j,u,1] += q1
            net[j,u,2] += q2
            net[j,u,3] += q3


@njit(cache=True)
def grow(x,sizes,y,raw,rules,values,reg,minimum,rate,fee,default_axis,
         workspace,levels,depth,prior,stabilizer,rows):
    hist,axis,net,queue,totals = workspace
    n = len(y)
    grad,hess = np.empty(n),np.empty(n)
    for i in range(n):
        e = math.exp(-abs(raw[i]))
        p = (1. if raw[i]>=0. else e)/(1.+e)
        grad[i],hess[i] = y[i]-p,e/((1.+e)*(1.+e))
        if stabilizer>0.:
            grad[i] -= stabilizer*(raw[i]-prior)
            hess[i] += stabilizer
    queue[0,0,0],queue[0,0,1],queue[0,0,2] = 0,0,len(rows)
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
        if best==0.:
            a,t = default_axis,0
        b,v,mask = a,t,12
        target = best
        price = fee
        template = -1
        if x.shape[1]>1:
            net.fill(0.)
            for i in range(active):
                k,lo,hi = queue[here,i]
                g,h = totals[i,0],totals[i,1]
                _corners(x,rows,lo,hi,a,t,grad,hess,g,h,reg,minimum,sizes,hist,net)
            win = np.argmax(net)
            partner,u,code = (win//4)//bins,(win//4)%bins,win%4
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
                col,cut,selected = b,v,mask
                ok = _right(x,rows,lo,hi,a,t,b,v,mask,grad,hess,g,h,reg,minimum)>0.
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
