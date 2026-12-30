"""Level-wise diagonal exchanges with preserved one-dimensional label margins."""
import math
import numpy as np
from ..direction_kernel import njit
from ..canopy_paths.kernel import _add,_totals
from ..pooled_paths.kernel import _divide,_choice,EPS
from ..shared_paths.kernel import _axes,_pairs,_right


@njit(cache=True)
def bounds(n,p):
    """Returns lower and upper signed counts for (+,-,-,+)."""
    return (-min(p[0],n[1]-p[1],n[2]-p[2],p[3]),
            min(n[0]-p[0],p[1],p[2],n[3]-p[3]))


@njit(cache=True)
def _extract(x,y,rows,lo,hi,a,t,b,v,mask,grad,hess,reg,minimum,out):
    n = np.zeros(4,np.int64)
    p = np.zeros(4,np.int64)
    h = np.zeros(4)
    gr,hr,count = 0.,0.,0
    for j in range(lo,hi):
        i = rows[j]
        cell = 2*int(x[i,a]>t)+int(x[i,b]>v)
        n[cell] += 1
        p[cell] += int(y[i])
        h[cell] += hess[i]
        if (mask>>cell)&1:
            gr += grad[i]
            hr += hess[i]
            count += 1
    g,total = out[0],out[1]
    out[2],out[3],out[4],out[5] = 0.,reg,0.,0.
    if min(count,hi-lo-count)<minimum or min(hr,total-hr)<=EPS:
        return 0.
    out[2] = gr-g*(hr/total)
    out[3] = reg+hr*(1.-hr/total)
    out[4],out[5] = bounds(n,p)
    if min(h)<=0.:
        return 0.
    return 1./(1./h[0]+1./h[1]+1./h[2]+1./h[3])


@njit(cache=True)
def solve(work,k,budget):
    """Saddle value for a common integer exchange budget.

    Columns 2..5 contain z,d and signed lower and upper bounds. The
    minimizer in the convex hull suffices for the robust jump, *not*
    for the integer adversary who moves before refitting. Columns
    6..8 store the robust jump, signed fractional optimizer and capacity
    in the unfavorable direction. Values are for twice the reduction.
    """
    cap,spent = 0.,0.
    step = abs(k)
    for i in range(len(work)):
        z,d,lo,hi = work[i,2],work[i,3],work[i,4],work[i,5]
        available = -lo if z*k>0. else hi
        work[i,8] = available
        spent += min(available,abs(z)/step)
        cap = max(cap,abs(z)*step/d)
    if spent<=budget:
        cap = 0.
    elif budget:
        left = 0.
        for _ in range(56):
            mid = (left+cap)*.5
            amount = 0.
            for i in range(len(work)):
                q = (abs(work[i,2])-work[i,3]*mid/step)/step
                amount += min(work[i,8],max(0.,q))
            if amount>budget:
                left = mid
            else:
                cap = mid
    worst,clean,spent,top,clips = 0.,0.,0.,0.,0
    for i in range(len(work)):
        z,d = work[i,2],work[i,3]
        q = (abs(z)-d*cap/step)/step
        change = min(work[i,8],max(0.,q)) if budget else 0.
        move = -change if z*k>0. else change
        residual = z+k*move
        jump = residual/d
        work[i,6],work[i,7] = jump,move
        worst += residual*jump
        clean += (2.*z-residual)*jump
        spent += change
        top = max(top,abs(jump)*step)
        clips += int(change>1.e-10)
    if spent>budget+1.e-7*(1.+budget):
        raise ArithmeticError("Invalid exchange allocation")
    return worst,clean,spent,cap,top,clips


@njit(cache=True)
def _guard(x,y,rows,queue,totals,a,t,b,v,mask,grad,hess,reg,minimum,scale,fixed,log):
    spread = 0.
    for i in range(len(queue)):
        _,lo,hi = queue[i]
        spread += _extract(x,y,rows,lo,hi,a,t,b,v,mask,grad,hess,reg,minimum,totals[i])
    k = -2. if mask==6 else (1. if mask==1 or mask==8 else -1.)
    budget = 1 if fixed else int(math.ceil(scale*math.sqrt(spread)))
    worst,clean,spent,cap,top,clips = solve(totals,k,budget)
    log[13],log[14],log[15] = worst,clean,spread
    log[16],log[17],log[18],log[19],log[20] = budget,spent,cap,top,clips
    return worst,clean


@njit(cache=True)
def grow(x,sizes,y,raw,rules,values,reg,minimum,rate,mode,fee,scale,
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
        adjust = False
        if mode and x.shape[1]>1:
            net.fill(0.)
            for i in range(active):
                k,lo,hi = queue[here,i]
                g,h = totals[i,0],totals[i,1]
                _pairs(x,rows,lo,hi,a,t,grad,hess,g,h,reg,minimum,sizes,hist,net,-1.)
            win = np.argmax(net)
            partner,u,code = (win//5)//bins,(win//5)%bins,win%5
            offer = net[partner,u,code]
            if offer-fee>best+EPS:
                trial = codes[code]
                levels[layer,11],levels[layer,12] = trial,offer
                levels[layer,21],levels[layer,22] = partner,u
                worst,clean = _guard(x,y,rows,queue[here,:active],totals[:active],a,t,partner,u,trial,
                                     grad,hess,reg,minimum,scale,mode==4,levels[layer])
                if clean>offer+1.e-7*(1.+offer) or worst>clean+1.e-7*(1.+clean):
                    raise ArithmeticError("Invalid protected gain")
                if mode==1 or mode==5 or worst-fee>best+EPS:
                    b,v,mask = partner,u,trial
                    adjust = mode==2 or mode==4 or mode==5
                    target = (clean if adjust else offer)-fee
        levels[layer,0],levels[layer,1],levels[layer,2] = active,a,t
        levels[layer,3],levels[layer,4],levels[layer,5] = b,v,mask
        levels[layer,6],levels[layer,7] = best,target
        used,paired,next_count = 0,0,0
        gain = -price if mask!=12 else 0.
        for i in range(active):
            k,lo,hi = queue[here,i]
            g,h = totals[i,0],totals[i,1]
            col,cut,selected = b,v,mask
            if mask!=12:
                ok = _right(x,rows,lo,hi,a,t,b,v,mask,grad,hess,g,h,reg,minimum)>0.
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
            jump = totals[i,6] if adjust else z/d
            gain += (2*z-d*jump)*jump
            used += 1
            if selected!=12:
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
