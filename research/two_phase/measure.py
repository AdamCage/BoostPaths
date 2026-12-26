"""Trajectory, retraining and conditional-risk estimators for phase experiments."""
import numpy as np
from scipy.special import softmax
from scipy.stats import wasserstein_distance

from laws import conditional


def norm(v):
    k = v.shape[-1]
    if k == 1:
        return np.abs(v[..., 0])
    if k == 2:
        return np.abs(v[..., 0]-v[..., 1])
    return np.sqrt(2/(k-1))*np.linalg.norm(v-v.mean(axis=-1, keepdims=True), axis=-1)


def safe_ratio(a, b):
    return np.divide(a, b, where=b > 1e-12, out=np.zeros_like(b, dtype=float))


def w1(a, b):
    # All lengths in the protocol divide the larger size.
    if len(b) % len(a) == 0:
        return np.mean(np.abs(np.repeat(np.sort(a), len(b)//len(a))-np.sort(b)))
    return wasserstein_distance(a,b)


def geometry(path, n, start, end):
    """Analyze increments start+1 ... end, including predecessor at start."""
    steps = np.diff(path[start-1:end+1], axis=0)
    k = steps.shape[-1]
    if k > 1:
        steps -= steps.mean(axis=-1,keepdims=True)
    lengths = np.linalg.norm(steps,axis=2) if k > 1 else abs(steps[...,0])
    tv = lengths[1:].sum(axis=0)
    bend = np.linalg.norm(np.diff(steps,axis=0),axis=2)
    h = safe_ratio(bend.sum(0),tv)
    h0 = safe_ratio(bend[1:].sum(0),tv)
    excess = safe_ratio(tv-np.linalg.norm(steps[1:].sum(0),axis=1),tv)
    tr, te = h[:n],h[n:]
    den = lengths[1:,:n]*lengths[:-1,:n]
    cos = safe_ratio((steps[1:,:n]*steps[:-1,:n]).sum(-1),den)
    good = den>1e-12
    coarse = steps[1:].reshape(-1,4,len(tv),k).sum(1)
    hc = safe_ratio(np.linalg.norm(np.diff(coarse,axis=0),axis=2).sum(0),
                    np.linalg.norm(coarse,axis=2).sum(0))
    sub = min(n,len(te)//2)
    moving = tv > 1e-12
    return dict(H=tr.mean(), W=w1(tr,te), S=excess[:n].mean(), WS=w1(excess[:n],excess[n:]),
                H4=hc[:n].mean(), W4=w1(hc[:n],hc[n:]), H0=h0[:n].mean(),
                W0=w1(h0[:n],h0[n:]), Wnoise=w1(te[:sub],te[sub:2*sub]),
                Htest=te.mean(), amplitude=tv[:n].mean()/(end-start)*(np.sqrt(2/(k-1)) if k>1 else 1),
                turn=1-cos[good].mean() if good.any() else 0., turn_valid=good.mean(),
                zero_train=1-moving[:n].mean(), zero_test=1-moving[n:].mean(),
                Hmoving=tr[moving[:n]].mean() if moving[:n].any() else 0.)


def pair_shape(curve, other, scale):
    """Both arrays have endpoints and 15 equidistant interior points on common X."""
    delta = (curve-other)*scale
    u = np.arange(1,16)[:,None,None]/16
    shape = delta[1:-1]-(1-u)*delta[0]-u*delta[-1]
    return norm(shape).mean(), norm(delta[-1]).mean()


def decompose(scores, test, weights, risks):
    """Exact finite-ensemble point values, influence values averaged in pairs for SE.

    scores: [R,N,K] at one time, risks: per-history unweighted test risks.
    The returned arrays have means equal to the point estimates.
    """
    center = np.average(scores,axis=0,weights=weights)
    floor = test.floor.mean()
    b = conditional(center,test).mean()-floor
    if scores.shape[-1] == 1:
        grad = 2*(center-test.target)
    else:
        grad = softmax(center,axis=-1)-test.target
    proj = np.einsum("rnk,nk->r",scores,grad)/len(center)
    b_if = weights*(b+proj-np.average(proj,weights=weights))
    v_if = weights*(risks-floor)-b_if
    if b_if.mean() < -1e-10 or v_if.mean() < -1e-10:
        raise ArithmeticError("Negative aggregate decomposition")
    return b_if,v_if


def local_profile(scores, test, weights):
    center = np.average(scores,axis=0,weights=weights)
    signal = conditional(center,test)-test.floor
    risk = conditional(scores,test)
    for name, mask in test.groups.items():
        if mask.any():
            observed = weights*risk[:,mask].mean(1)
            irreducible = test.floor[mask].mean()*weights.mean()
            b = signal[mask].mean()*weights.mean()
            yield dict(group=name, count=int(mask.sum()), risk=observed.mean(),
                       floor=irreducible, B=b, V=observed.mean()-b-irreducible)
