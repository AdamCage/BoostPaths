"""Penalized additive logits on the shared training grid. No validation labels."""
from math import exp, log1p

import numpy as np
from ..direction_kernel import njit

PASSES = 6
RIDGE = 4.
MODES = ("plain", "ridge", "smooth")


@njit(cache=True)
def block(count, grad, old, rho):
    """Solve the constrained quadratic with two RHS and one tridiagonal factor."""
    k = len(count)
    diag = count*.25 + RIDGE
    v = count*.25*old + grad
    w = count.copy()
    for j in range(k):
        diag[j] += rho*((j>0)+(j<k-1))
        if j:
            ratio = rho/diag[j-1]
            diag[j] -= ratio*rho
            v[j] += ratio*v[j-1]
            w[j] += ratio*w[j-1]
    cv = cw = 0.
    for j in range(k-1,-1,-1):
        if j+1<k:
            v[j] += rho*v[j+1]
            w[j] += rho*w[j+1]
        v[j] /= diag[j]
        w[j] /= diag[j]
        cv += count[j]*v[j]
        cw += count[j]*w[j]
    return v-(cv/cw)*w


@njit(cache=True)
def _p(f):
    t = exp(-abs(f))
    return (1. if f>=0. else t)/(1.+t)


@njit(cache=True)
def _objective(y,f,beta,sizes,penalty):
    value = 0.
    for i in range(len(f)):
        value += max(0.,f[i])-y[i]*f[i]+log1p(exp(-abs(f[i])))
    for j in range(len(sizes)):
        for b in range(sizes[j]):
            value += .5*RIDGE*beta[j,b]**2
            if b:
                value += .5*penalty[j]*(beta[j,b]-beta[j,b-1])**2
    return value


@njit(cache=True)
def _run(grid,sizes,y,bias,penalty,passes):
    n = len(y)
    f = np.full(n,bias)
    beta = np.zeros((len(sizes),int(sizes.max())))
    count = np.zeros_like(beta)
    for j in range(len(sizes)):
        for i in range(n):
            count[j,grid[j,i]] += 1.
    loss = np.empty(passes+1)
    loss[0] = _objective(y,f,beta,sizes,penalty)
    for t in range(passes):
        for j in range(len(sizes)):
            k = sizes[j]
            if k==1:
                continue
            grad = np.zeros(k)
            for i in range(n):
                grad[grid[j,i]] += y[i]-_p(f[i])
            old = beta[j,:k]
            changed = block(count[j,:k],grad,old,penalty[j])
            for i in range(n):
                b = grid[j,i]
                f[i] += changed[b]-old[b]
            old[:] = changed
        # The unpenalized intercept has the same 1/4 curvature majorizer.
        g = 0.
        for i in range(n):
            g += y[i]-_p(f[i])
        step = 4.*g/n
        f += step
        bias += step
        loss[t+1] = _objective(y,f,beta,sizes,penalty)
    return bias,beta,loss,count,f


def fit_start(encoded,y,mode):
    """Six cyclic passes, ordered by column. Binary indicators never get a smoothing penalty."""
    if mode not in MODES:
        raise ValueError("Unknown additive start")
    grid,_,sizes,_ = encoded
    bias = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    penalty = np.where((sizes>2)&(mode=="smooth"),RIDGE*(sizes-1),0.)
    bias,beta,loss,counts,f = _run(grid,sizes,y,bias,penalty,0 if mode=="plain" else PASSES)
    effects = [b[:k].copy() for b,k in zip(beta,sizes,strict=True)]
    drift = np.max(np.abs(np.sum(counts*beta,axis=1)))/len(y)
    roughness = sum(float(np.sum(np.diff(b)**2)) for b in effects if len(b)>2)
    if not np.all(np.isfinite(loss)) or np.any(np.diff(loss)>1.e-10*(1.+loss[0])):
        raise ArithmeticError("Additive objective increased")
    trace = dict(loss=loss.tolist(),drift=float(drift),roughness=roughness,
                 rms=float(np.sqrt(np.mean((f-bias)**2))),
                 active=sum(int(np.any(b)) for b in effects),bias=bias)
    return bias,effects,trace
