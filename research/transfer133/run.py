"""Conditional risk of choosing a centered vs fixed split on four binomial cells."""
from pathlib import Path
from math import exp

from research.joint115 import run as source
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binom

OUT = Path("results/133")
DEN = 27
SCALE = 40*DEN**2
X = np.array([-1,-1,1,1])
Z = np.array([-1,1,-1,1])


def design(n, eighths, offset, mode):
    if n%16 or n<=0 or eighths not in (4,6,7) or abs(offset)>20 or mode not in ("center","fixed"):
        raise ValueError("Outside the four-cell design")
    count = n//16*np.where(Z>0,eighths,8-eighths)
    prob = (50+offset+8*X+20*Z)/100.
    # Slopes from A are 16/27 and 40/27. Store levels in multiples of 1/27.
    u = 8*X
    v = 40*(Z>0)-5*(eighths if mode=="center" else 4)
    coefficient = 40*DEN*(v-u)
    constant = -20*DEN*(v-u)@count-5*(v*v-u*u)@count-14*DEN**2
    return count,prob,coefficient,int(constant)


def distribution(count,prob,coeff):
    """Two independent binomials, signed integer coefficients on a compressed lattice."""
    jump = int(np.gcd.reduce(abs(coeff))) or 1
    mass,origin = np.ones(1),0
    for m,p,c in zip(count,prob,coeff,strict=True):
        if not c:
            continue
        step = abs(c)//jump
        pmf = np.zeros(m*step+1)
        pmf[::step] = binom.pmf(np.arange(m+1),m,p)
        if c<0:
            pmf = pmf[::-1]
            origin += c*m
        mass = np.convolve(mass,pmf)
    if abs(mass.sum()-1)>1e-11:
        raise ArithmeticError("Not a probability distribution")
    return origin+jump*np.arange(len(mass)),mass


def exact(count,prob,coeff,bias):
    """Return both tails directly. A zero score goes to the axis."""
    i,a = distribution(count[:2],prob[:2],coeff[:2])
    j,b = distribution(count[2:],prob[2:],coeff[2:])
    k = np.searchsorted(j,-bias-i,side="right")
    left = a@np.r_[0.,np.cumsum(b)][k]
    right = a@np.r_[np.cumsum(b[::-1])[::-1],0.][k]
    return np.clip([left,right],0.,1.)


def bounds(count,prob,coeff,bias):
    """Upper bound probability of moving from the mean to or across zero."""
    w,offset = coeff/SCALE,bias/SCALE
    gap = (count*prob)@w+offset
    value = abs(gap)
    hoeffding = exp(-2*value**2/(count@(w*w)))
    # Bound P(T >= 0) for T equal to the gap with a sign giving negative mean.
    sign = -1 if gap>0 else 1
    c = w*sign
    a = offset*sign
    logit = np.log(prob)-np.log1p(-prob)
    low,high = 0.,128.
    for _ in range(60):
        t = .5*(low+high)
        if a+count@(c*expit(logit+t*c))>0:
            high = t
        else:
            low = t
    cumulant = low*a+count@np.logaddexp(np.log1p(-prob),np.log(prob)+low*c)
    return gap,hoeffding,exp(min(cumulant,0.))


def jobs():
    return [(n,q,b,mode) for n in (32,64,128,256,512,1024) for q in (4,6,7)
            for b in (-20,0,20) for mode in ("center","fixed")]


def signature():
    return dict(designs=[list(r) for r in jobs()],files={p:source.hash_file(p) for p in
        ("research/transfer133/plan.md","research/transfer133/run.py","src/boostpaths/adaptive_kernel.py")})


def fit(job):
    n,q,b,mode = job
    count,prob,c,k = design(n,q,b,mode)
    ref = bounds(*design(n,q,b,"center"))[0]
    gap,h,ch = bounds(count,prob,c,k)
    axis,multi = exact(count,prob,c,k)
    if abs(ref)<1e-10:
        raise ValueError("Ambiguous profiled optimum")
    error = axis if ref>0 else multi
    low,high = (0.,min(h,ch)) if ref*gap>=0 else (1.-min(h,ch),1.)
    return dict(n=n,share=q/8,offset=b/100,mode=mode,target=ref,mean=gap,wrong=error,
                regret=abs(ref)*error/n,hoeffding=h,chernoff=ch,low=low,high=high)


def tables(rows):
    if [(r["n"],8*r["share"],100*r["offset"],r["mode"]) for r in rows]!=jobs():
        raise ValueError("Unexpected designs")
    for r in rows:
        if not 0<=r["low"]<=r["wrong"]+1e-11<=r["high"]+2e-11<=1.+2e-11:
            raise ValueError("Tail outside bounds")
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        if a["target"]!=b["target"] or (a["share"]==.5 and a["wrong"]!=b["wrong"]):
            raise ValueError("Unpaired design")
    frame = pd.DataFrame(rows)
    means = frame.groupby(["share","mode"],as_index=False)[["wrong","regret"]].mean()
    return dict(means=means,cells=frame)


if __name__=="__main__":
    source.run(OUT,signature,jobs,fit,tables)
