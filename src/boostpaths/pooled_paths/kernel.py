"""Level-wise selection of one shared split, its participants and local deviations."""
import math
import numpy as np

from ..direction_kernel import njit
from ..angle_paths.kernel import _axis,_joint,FLAT
from ..canopy_paths.kernel import _add,_partition,_totals
from .envelope import _sweep

EPS = 1.e-10


@njit(cache=True)
def _propose(hist,sizes,n,g,h,reg,minimum,rho,option,length,upper,u,q,w):
    """Emit the positive excess above each parent's outside option at each cut.

    A cut in a bin empty in THIS parent still induces a useful partition if
    another parent has data there. Keep the entire threshold plateau.
    """
    for j in range(len(sizes)):
        base = j*hist.shape[1]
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
            val = z*z/denom-option
            if val>0.:
                cut = base+t
                k = length[cut]
                length[cut] += 1
                upper[cut] += val
                u[cut,k],q[cut,k] = z/denom,val
                w[cut,k] = denom if rho<0. else rho*(denom/(denom+rho))


@njit(cache=True)
def _select(length,upper,u,q,w,rho,events,owners,delayed=False):
    """Try the strongest optimistic competitor first. Prune by the unpooled fit."""
    winner,location,score = -1,0.,0.
    calls = 0
    if rho==0.:
        c = np.argmax(upper)
        return (c if upper[c]>EPS else -1),0.,upper[c],0
    first = np.argmax(upper)
    for i in range(-1,0 if delayed else len(upper)):
        if i==first:
            continue
        c = first if i<0 else i
        if upper[c]<=score+EPS:
            continue
        calls += 1
        val,t = _sweep(length[c],u[c],q[c],w[c],events,owners,score)
        if val>score+EPS:
            winner,location,score = c,t,val
    return winner,location,score,calls


@njit(cache=True)
def _divide(x,rows,lo,hi,a,t,b,v,mask,grad,hess):
    """Accumulate the right sums while partitioning. Rules use the 243 layout."""
    i,j = lo,hi
    g,h = 0.,0.
    while i<j:
        r = rows[i]
        address = 2*int(x[r,a]>t)+int(x[r,b]>v)
        if (mask>>address)&1:
            j -= 1
            g += grad[r]
            h += hess[r]
            rows[i],rows[j] = rows[j],rows[i]
        else:
            i += 1
    return j,g,h


@njit(cache=True)
def _choice(x,rows,lo,hi,g,h,reg,minimum,rho,beta,shared,cut,option,grad,hess):
    if shared<0:
        return False
    r,s,w = 0,0.,0.
    for i in range(lo,hi):
        k = rows[i]
        if x[k,shared]>cut:
            r += 1
            s += grad[k]
            w += hess[k]
    if min(r,hi-lo-r)<minimum or min(w,h-w)<=EPS:
        return False
    z = s-g*(w/h)
    d = reg+w*((h-w)/h)
    shrink = d if rho<0. else rho*(d/(d+rho))
    return z*z/d - shrink*(beta-z/d)**2>option


@njit(cache=True)
def _fallback(hist,small,sizes,x,rows,lo,hi,g,h,reg,minimum,grad,hess,
              price,fee,pairs,local):
    axis = _axis(hist,sizes,hi-lo,g,h,reg,minimum)
    a,t,gain = axis[0],axis[1],axis[2]
    if a<0:
        return 0.
    b,v,mask = a,t,12
    if pairs:
        mid = _partition(x,rows,lo,hi,a,t)
        right = hi-mid<mid-lo
        l,r = (mid,hi) if right else (lo,mid)
        small.fill(0.)
        _add(small,x,grad,hess,rows,l,r,1)
        b,v,mask,_,extra,_ = _joint(hist,small,sizes,axis,hi-lo,g,h,reg,minimum,fee,right,FLAT)
        gain += extra
    if gain>price+EPS:
        local[0],local[1],local[2],local[3],local[4] = a,t,b,v,mask
        return gain-price
    return 0.


@njit(cache=True)
def grow(x,sizes,y,raw,rules,values,reg,minimum,rate,rho,price,fee,pairs,
         local_ok,workspace,levels,selected,depth,prior,stabilizer,delayed):
    hist,small,length,upper,u,q,w,events,owners = workspace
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
    capacity = u.shape[1]
    queue = np.empty((2,capacity,3),np.int64)
    queue[0,0,0],queue[0,0,1],queue[0,0,2] = 0,0,n
    active = 1
    option = np.empty(capacity)
    totals = np.empty((capacity,2))
    local = np.empty((capacity,5),np.int32)
    bins = hist.shape[1]
    for layer in range(depth):
        if not active:
            break
        here,after = layer%2,1-layer%2
        upper.fill(0.)
        length.fill(0)
        base = 0.
        charge = 0. if active==1 else price
        for i in range(active):
            k,lo,hi = queue[here,i]
            hist.fill(0.)
            _add(hist,x,grad,hess,rows,lo,hi,1)
            g,h = _totals(hist)
            totals[i,0],totals[i,1] = g,h
            if layer==0:
                values[0] = rate*g/(h+reg)
            option[i] = 0.
            if local_ok:
                option[i] = _fallback(hist,small,sizes,x,rows,lo,hi,g,h,reg,minimum,
                                      grad,hess,charge,fee,pairs,local[i])
            base += option[i]
            _propose(hist,sizes,hi-lo,g,h,reg,minimum,rho,option[i],length,upper,u,q,w)
        common,beta,extra,calls = _select(length,upper,u,q,w,rho,events,owners,delayed)
        shared,cut = common//bins,common%bins
        if common<0:
            shared,cut = -1,-1
        levels[layer,0],levels[layer,1],levels[layer,2] = active,shared,cut
        levels[layer,3],levels[layer,4],levels[layer,5] = beta,base,extra
        levels[layer,6],levels[layer,7] = upper.max(),calls
        used,gain,next_count = 0,0.,0
        for i in range(active):
            k,lo,hi = queue[here,i]
            g,h = totals[i]
            pooled = _choice(x,rows,lo,hi,g,h,reg,minimum,rho,beta,shared,cut,option[i],grad,hess)
            if pooled:
                a,t,b,v,mask = shared,cut,shared,cut,12
                selected[k] = True
                used += 1
            elif option[i]>0.:
                a,t,b,v,mask = local[i]
            else:
                for j in range(lo,hi):
                    raw[rows[j]] += values[k]
                continue
            mid,gr,hr = _divide(x,rows,lo,hi,a,t,b,v,mask,grad,hess)
            if min(mid-lo,hi-mid)<minimum:
                raise ArithmeticError("Tree partition disagrees with histogram")
            s = hr/h
            z = gr-s*g
            d = reg+hr*(1.-s)
            if pooled and rho<0.:
                jump = beta
                gain += 2*z*jump-d*jump*jump
            elif pooled:
                jump = (z+rho*beta)/(d+rho)
                gain += 2*z*jump-d*jump*jump-rho*(jump-beta)**2
            else:
                jump = z/d
                gain += z*jump-charge-(fee if mask!=12 else 0.)
            rules[k,0],rules[k,1],rules[k,2] = a,t,b
            rules[k,3],rules[k,4] = v,mask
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
        levels[layer,8],levels[layer,9] = used,gain
        if not math.isfinite(gain) or abs(gain-base-extra)>1.e-7*(1.+abs(gain)):
            raise ArithmeticError("Joint score disagrees with deployed jumps")
        active = next_count
