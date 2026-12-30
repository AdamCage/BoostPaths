"""Greedy local gates in a Hessian-orthogonal basis of tree jumps.

The axis and pair scans reuse the partition and histogram convention of
CanopyBoost (243). The values optimized here are differences of child means.
"""
import math
import numpy as np
from ..direction_kernel import njit
from ..canopy_paths.kernel import _add, _partition, _repair, _totals, _subtract

JUMP, OPEN, FLAT, ANGLE, RESIDUAL = range(5)


@njit(cache=True,inline="always")
def _value(n, g, h, total, grad, hess, reg, minimum):
    if n < minimum or total-n < minimum or h <= 1.e-10 or hess-h <= 1.e-10:
        return -np.inf
    z = g-grad*(h/hess)
    return z*z/(reg+h*((hess-h)/hess))


@njit(cache=True,inline="always")
def _charge(mode,h0,h1,b0,b1,reg):
    """Fraction of the flat fee. b0 and b1 are masses sent right by B."""
    if mode==OPEN:
        return 0.
    if mode==FLAT:
        return 1.
    h = h0+h1
    v = h0*(h1/h)
    w = (b0+b1)*((h0-b0+h1-b1)/h)
    if w<=0.:
        return 0.
    # Within-axis variance is V_B (1-rho²), stable near equality of the bits.
    p = max(0.,min(1.,b0/h0))
    q = max(0.,min(1.,b1/h1))
    r = h0*p*(1.-p)+h1*q*(1.-q)
    if mode==RESIDUAL:
        return r/(r+reg*max(0.,1.-(p-q)**2)) if r>0. else 0.
    c,d = v/(v+reg),w/(w+reg)
    s2 = min(1.,r/w)
    return .5*(d-c+math.sqrt((d-c)**2+4.*c*d*s2))


@njit(cache=True)
def _axis(hist, sizes, n, g, h, reg, minimum):
    best, a, u = -np.inf, -1, -1
    count, grad, hess = 0, 0., 0.
    for j in range(len(sizes)):
        m, s, w = 0, 0., 0.
        for t in range(sizes[j]):
            if hist[j,t,0]==0.:
                continue
            m += int(hist[j,t,0])
            s += hist[j,t,1]
            w += hist[j,t,2]
            gain = _value(m,s,w,n,g,h,reg,minimum)
            if gain > best+1.e-10:
                best,a,u,count,grad,hess = gain,j,t,m,s,w
    return a,u,best,count,grad,hess


@njit(cache=True)
def _joint(hist, small, sizes, axis, n, g, h, reg, minimum, penalty, right, mode):
    """Scan four corners and the off-diagonal. Return mask and closest cached union."""
    a,u,seed,n0,g0,h0 = axis
    n1,g1,h1 = n-n0,g-g0,h-h0
    best, b, v, gate, cached, price = seed,a,u,12,12,0.
    for j in range(len(sizes)):
        if j==a:
            continue
        i0,i1,s0,s1,w0,w1 = 0,0,0.,0.,0.,0.
        for t in range(sizes[j]):
            if hist[j,t,0]==0.:
                continue
            count = int(small[j,t,0])
            grad,hess = small[j,t,1],small[j,t,2]
            other = int(hist[j,t,0])-count
            diff,rest = hist[j,t,1]-grad,hist[j,t,2]-hess
            if right:
                count,grad,hess,other,diff,rest = other,diff,rest,count,grad,hess
            i0 += count
            s0 += grad
            w0 += hess
            i1 += other
            s1 += diff
            w1 += rest
            if i0+i1==n:
                break
            # Keep genuine two-field splits on the global truth table.
            # A corner can be supported even if the diagonal is empty.
            for code in (1,2,4,8,6):
                if code==1:
                    r,z,d,f,l = i0,s0,w0,i0,0
                elif code==2:
                    r,z,d,f,l = n0-i0,g0-s0,h0-w0,n0-i0,0
                elif code==4:
                    r,z,d,f,l = i1,s1,w1,0,i1
                elif code==8:
                    r,z,d,f,l = n1-i1,g1-s1,h1-w1,0,n1-i1
                else:
                    r,z,d,f,l = n0-i0+i1,g0-s0+s1,h0-w0+w1,n0-i0,i1
                gain = _value(r,z,d,n,g,h,reg,minimum)
                if gain<=best+1.e-10:
                    continue
                b0 = w0 if code==1 else (h0-w0 if code==2 or code==6 else 0.)
                b1 = w1 if code==4 or code==6 else (h1-w1 if code==8 else 0.)
                charge = penalty*_charge(mode,h0,h1,b0,b1,reg)
                score = gain-charge
                if score > best+1.e-10:
                    best,b,v,gate,price = score,j,t,code,charge
                    cached = (3 if 2*f>n0 else 0)+(12 if 2*l>n1 else 0)
    return b,v,gate,cached,best-seed,price


@njit(cache=True)
def grow(x, sizes, y, raw, rules, values, reg, minimum, rate, penalty, stack, mode):
    """Grow one depth-limited tree, writing updates on the original rows."""
    n,limit = len(y),len(rules)
    positions = np.empty((len(stack),3),dtype=np.int64)
    positions[0,0],positions[0,1],positions[0,2] = 0,0,n
    rows = np.arange(n)
    grad,hess = np.empty(n),np.empty(n)
    for i in range(n):
        e = math.exp(-abs(raw[i]))
        p = (1. if raw[i]>=0. else e)/(1.+e)
        grad[i],hess[i] = y[i]-p,e/((1.+e)*(1.+e))
    stack[0].fill(0.)
    _add(stack[0],x,grad,hess,rows,0,n,1)
    # Counts: binary, corners, XOR, rows offered, rows scanned, corrections,
    # full rescan on the smaller side of the winning gate, net gain margin, fee paid, total net split gain and selected jump norm.
    counts = np.zeros(11)
    top = 0
    while top >= 0:
        k,lo,hi = positions[top,0],positions[top,1],positions[top,2]
        hist = stack[top]
        g,h = _totals(hist)
        total = hi-lo
        if k==0:
            values[0] = g/(h+reg)
        if k<limit and total>=2*minimum:
            axis = _axis(hist,sizes,total,g,h,reg,minimum)
            a,u,seed,n0,_,_ = axis
            if a>=0:
                mid = _partition(x,rows,lo,hi,a,u)
                if mid-lo!=n0:
                    raise ValueError("Histogram count changed")
                small = stack[top+1]
                small.fill(0.)
                right = hi-mid < mid-lo
                l,r = (mid,hi) if right else (lo,mid)
                _add(small,x,grad,hess,rows,l,r,1)
                counts[3] += total
                counts[4] += r-l
                b,v,code,cached,delta,price = a,u,12,12,0.,0.
                if mode!=JUMP:
                    b,v,code,cached,delta,price = _joint(
                        hist,small,sizes,axis,total,g,h,reg,minimum,penalty,right,mode)
                if seed+delta>1.e-10:
                    if code!=12:
                        mid,edits = _repair(hist,small,right,cached,code,u,v,a,b,
                                            x,grad,hess,rows,lo,hi)
                        counts[5] += edits
                        counts[6] += min(mid-lo, hi-mid)
                        counts[7] += delta
                        counts[8] += price
                        if edits>min(mid-lo,hi-mid):
                            raise ValueError("Correction exceeded rebuild")
                        right = True
                    counts[0 if code==12 else (2 if code==6 else 1)] += 1
                    rules[k,0],rules[k,1],rules[k,2] = a,u,b
                    rules[k,3],rules[k,4] = v,code
                    _subtract(hist,small)
                    first,second = 2*k+1,2*k+2
                    left_id,right_id = top+int(not right),top+int(right)
                    # The child with stack index top+1 owns 'small'.
                    gr,hr = _totals(small)
                    if not right:
                        gr,hr = g-gr,h-hr
                    t = hr/h
                    jump = (gr-t*g)/(reg+hr*(1.-t))
                    values[first] = values[k]-t*jump
                    values[second] = values[k]+(1.-t)*jump
                    counts[9] += seed+delta
                    counts[10] += jump*jump
                    positions[left_id,0],positions[left_id,1],positions[left_id,2] = first,lo,mid
                    positions[right_id,0],positions[right_id,1],positions[right_id,2] = second,mid,hi
                    values[k] *= rate
                    top += 1
                    continue
        values[k] *= rate
        for i in range(lo,hi):
            raw[rows[i]] += values[k]
        top -= 1
    return counts
