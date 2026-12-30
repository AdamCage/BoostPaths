"""Local binary gates over quantized columns. All gains are twice Newton gains."""
import math
import numpy as np
from ..direction_kernel import njit


@njit(cache=True, inline="always")
def _value(n, g, h, total, grad, hess, reg, minimum):
    if n < minimum or total-n < minimum or h <= 1.e-10 or hess-h <= 1.e-10:
        return -np.inf
    return g*g/(h+reg)+(grad-g)*(grad-g)/(hess-h+reg)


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
def _joint(hist, small, sizes, axis, n, g, h, reg, minimum, penalty, right, allow_xor=True):
    """Scan four corners and the off-diagonal. Return mask and closest cached union."""
    a,u,seed,n0,g0,h0 = axis
    n1,g1,h1 = n-n0,g-g0,h-h0
    best, b, v, gate, cached = seed+penalty,a,u,12,12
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
                if code==6 and not allow_xor:
                    continue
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
                if gain > best+1.e-10:
                    best,b,v,gate = gain,j,t,code
                    cached = (3 if 2*f>n0 else 0)+(12 if 2*l>n1 else 0)
    return b,v,gate,cached,best-seed-penalty


@njit(cache=True)
def _add(hist, x, grad, hess, rows, lo, hi, sign):
    for k in range(lo,hi):
        i = rows[k]
        g,h = grad[i]*sign,hess[i]*sign
        for j in range(x.shape[1]):
            t = x[i,j]
            hist[j,t,0] += sign
            hist[j,t,1] += g
            hist[j,t,2] += h


@njit(cache=True)
def _partition(x, rows, lo, hi, col, cut):
    i,j = lo,hi-1
    while i <= j:
        if x[rows[i],col] <= cut:
            i += 1
        else:
            rows[i],rows[j] = rows[j],rows[i]
            j -= 1
    return i


@njit(cache=True)
def _repair(hist, small, right, cached, code, u, v, a, b, x, grad, hess, rows, lo, hi):
    """Replace 'small' by the gate-1 histogram and partition, touching only flips."""
    own = 12 if right else 3
    if cached==0:
        small.fill(0.)
    elif cached==15:
        small[:] = hist
    elif cached!=own:
        for j in range(len(hist)):
            for t in range(hist.shape[1]):
                for k in range(3):
                    small[j,t,k] = hist[j,t,k]-small[j,t,k]
    i,end,edits = lo,hi-1,0
    while i<=end:
        row = rows[i]
        addr = 2*int(x[row,a]>u)+int(x[row,b]>v)
        flag = (code >> addr)&1
        change = flag-((cached >> addr)&1)
        if change!=0:
            edits += 1
            g,h = grad[row]*change,hess[row]*change
            for j in range(x.shape[1]):
                t = x[row,j]
                small[j,t,0] += change
                small[j,t,1] += g
                small[j,t,2] += h
        if flag:
            rows[i],rows[end] = rows[end],row
            end -= 1
        else:
            i += 1
    return i,edits


@njit(cache=True)
def _totals(hist):
    g,h = 0.,0.
    for t in range(hist.shape[1]):
        g += hist[0,t,1]
        h += hist[0,t,2]
    return g,h


@njit(cache=True)
def _subtract(hist, child):
    for j in range(len(hist)):
        for t in range(hist.shape[1]):
            for k in range(3):
                hist[j,t,k] -= child[j,t,k]


@njit(cache=True)
def grow(x, sizes, y, raw, rules, values, reg, minimum, rate, penalty, stack, allow_xor=True):
    """Grow one depth-limited tree, writing updates on the original rows."""
    n,limit = len(y),len(rules)
    positions = np.empty((len(stack),3),dtype=np.int64)
    positions[0,0],positions[0,1],positions[0,2] = 0,0,n
    rows = np.arange(n)
    grad,hess = np.empty(n),np.empty(n)
    for i in range(n):
        p = 1./(1.+math.exp(-raw[i]))
        grad[i],hess[i] = y[i]-p,p*(1.-p)
    stack[0].fill(0.)
    _add(stack[0],x,grad,hess,rows,0,n,1)
    # Counts: binary, corners, XOR, rows offered, rows scanned, corrections,
    # full rescan on the smaller side of the winning gate, selected gain margin.
    counts = np.zeros(8)
    top = 0
    while top >= 0:
        k,lo,hi = positions[top,0],positions[top,1],positions[top,2]
        hist = stack[top]
        g,h = _totals(hist)
        total = hi-lo
        values[k] = rate*max(-5.,min(5.,g/(h+reg)))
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
                b,v,code,cached,delta = a,u,12,12,0.
                if penalty>=0.:
                    b,v,code,cached,delta = _joint(
                        hist,small,sizes,axis,total,g,h,reg,minimum,penalty,right,allow_xor)
                if seed+delta>g*g/(h+reg)+1.e-10:
                    if code!=12:
                        mid,edits = _repair(hist,small,right,cached,code,u,v,a,b,
                                            x,grad,hess,rows,lo,hi)
                        counts[5] += edits
                        counts[6] += min(mid-lo, hi-mid)
                        counts[7] += delta
                        if edits>min(mid-lo,hi-mid):
                            raise ValueError("Correction exceeded rebuild")
                        right = True
                    counts[0 if code==12 else (2 if code==6 else 1)] += 1
                    rules[k,0],rules[k,1],rules[k,2] = a,u,b
                    rules[k,3],rules[k,4] = v,code
                    _subtract(hist,small)
                    first,second = 2*k+1,2*k+2
                    left_id,right_id = top+int(not right),top+int(right)
                    positions[left_id,0],positions[left_id,1],positions[left_id,2] = first,lo,mid
                    positions[right_id,0],positions[right_id,1],positions[right_id,2] = second,mid,hi
                    top += 1
                    continue
        for i in range(lo,hi):
            raw[rows[i]] += values[k]
        top -= 1
    return counts


@njit(cache=True)
def predict(x, bias, rules, values):
    out = np.full(len(x),bias)
    for t in range(len(rules)):
        rule = rules[t]
        for i in range(len(x)):
            k = 0
            while k<len(rule) and rule[k,0]>=0:
                a = int(x[i,rule[k,0]]>rule[k,1])
                b = int(x[i,rule[k,2]]>rule[k,3])
                k = 2*k+1+((rule[k,4]>>(2*a+b))&1)
            out[i] += values[t,k]
    return out


@njit(cache=True)
def advance(raw, update, y):
    total = 0.
    for i in range(len(y)):
        raw[i] += update[i]
        z = raw[i]*(1.-2.*y[i])
        total += max(z,0.)+math.log1p(math.exp(-abs(z)))
    return total/len(y)
