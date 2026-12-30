"""An independent oracle for the level game. Standard library only.

Columns in rows are z, d, lower and upper signed bounds on the cycle.
The main kernel uses bisection. This module sweeps breakpoints instead.
"""
from heapq import heappush,heappop
from math import fsum,isfinite


def project(r,w,c,budget):
    """Solve the capped projector, including empty and saturated faces."""
    target = [min(x,y) for x,y in zip(r,c,strict=True)]
    if not budget:
        return [0.]*len(r)
    if fsum(target)<=budget:
        return target
    events = []
    for x,y,a in zip(r,w,c,strict=True):
        if x and a:
            events += [(x*y,1./y),(max(0.,x-a)*y,-1./y)]
    slope,total = 0.,0.
    previous = max(events)[0]
    for point,delta in sorted(events,reverse=True):
        new = total+slope*(previous-point)
        if slope>0. and new>=budget:
            tau = previous-(budget-total)/slope
            return [min(a,max(0.,x-tau/y)) for x,y,a in zip(r,w,c,strict=True)]
        previous,total,slope = point,new,slope+delta
    if abs(total-budget)>1.e-8*(1.+budget):
        raise ArithmeticError("Breakpoint sweep")
    return target


def bound(w,budget):
    """Sharp uniform upper bound for the cost of committing before the attack."""
    f = project([.5]*len(w),w,[1.]*len(w),budget)
    return fsum(x*(1.-x)*v for x,v in zip(f,w,strict=True))


def refit(r,w,c,budget):
    """Integer optimum after a new fit. Optimal by monotone marginal savings."""
    used = [0]*len(w)
    heap = []
    def add(i):
        value = w[i]*(2.*(r[i]-used[i])-1.)
        if used[i]<c[i] and value>0.:
            heappush(heap,(-value,i))
    for i in range(len(w)):
        add(i)
    for _ in range(budget):
        if not heap:
            break
        _,i = heappop(heap)
        used[i] += 1
        add(i)
    return fsum(y*(x-u)**2 for x,y,u in zip(r,w,used,strict=True)),used


def oracle(rows,k,budget):
    if (k not in (-2,-1,1) or type(budget) is not int or budget<0 or
            not all(isfinite(z) and isfinite(d) and d>0. and lo<=0<=hi and
                    lo==int(lo) and hi==int(hi) for z,d,lo,hi in rows)):
        raise ValueError("Invalid game")
    r = [abs(z/k) for z,d,lo,hi in rows]
    w = [k*k/d for z,d,lo,hi in rows]
    c = [int(-lo if z*k>0 else hi) for z,d,lo,hi in rows]
    t = project(r,w,c,budget)
    b = [(z+(-k if z*k>0 else k)*u)/d for u,(z,d,lo,hi) in zip(t,rows,strict=True)]
    nominal = fsum(z*z/d for z,d,_,_ in rows)
    clean = fsum(q*(2*z-d*q) for q,(z,d,_,_) in zip(b,rows,strict=True))
    worst = fsum(q*q*d for q,(_,d,_,_) in zip(b,rows,strict=True))
    # Integer best response to the committed jumps is a linear knapsack.
    left,drops = budget,[]
    for slope,cap in sorted(zip([2*abs(q*k) for q in b],c,strict=True),reverse=True):
        n = min(left,cap)
        drops.append(n*slope)
        left -= n
    lower = clean-fsum(drops)
    integer,_ = refit(r,w,c,budget)
    upper = bound(w,budget)
    slack = 1.e-8*(1.+nominal)
    if (abs(lower-worst)>slack or not -slack<=integer-worst<=upper+slack or
            integer>nominal+slack or clean>nominal+slack or worst>clean+slack):
        raise ArithmeticError("Invalid game certificate")
    return dict(nominal=nominal,worst=worst,clean=clean,spent=fsum(t),integer=integer,
                bound=upper,gap=max(0.,integer-worst),error=abs(lower-worst)),b
