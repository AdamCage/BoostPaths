"""Integrate a validation winner over within-class transfers.

For row i with label c, remove u*T_c/n_c copies of every row in that
class and add u*T_c copies of row i. Take a uniform row and u in [0,1].
The mean validation measure and both class totals are unchanged. Each
candidate has a fixed validation-selected stopping time throughout.
"""
from typing import NamedTuple
import numpy as np
from ..direction_kernel import njit


class Vote(NamedTuple):
    weights: np.ndarray
    losses: np.ndarray
    slopes: np.ndarray
    low: np.ndarray
    high: np.ndarray
    regret: float
    bound: float
    switches: int


@njit(cache=True)
def _intervals(loss,slopes):
    """Intersect all pairwise half intervals. First index wins coincident lines."""
    n,k = slopes.shape
    low,high = np.zeros_like(slopes),np.ones_like(slopes)
    for i in range(n):
        for j in range(k):
            for r in range(j):
                d = slopes[i,j]-slopes[i,r]
                a = loss[r]-loss[j]
                if d>0.:
                    z = a/d
                    high[i,j] = min(high[i,j],z)
                    low[i,r] = max(low[i,r],z)
                elif d<0.:
                    z = a/d
                    low[i,j] = max(low[i,j],z)
                    high[i,r] = min(high[i,r],z)
                elif a<=0.:
                    high[i,j] = 0.
                else:
                    high[i,r] = 0.
    weights = np.zeros(k)
    spread = 0.
    switches = 0
    for i in range(n):
        area = 0.
        switches -= 1
        for j in range(k):
            if low[i,j]>=high[i,j]:
                low[i,j] = 0.
                high[i,j] = 0.
                continue
            mass = high[i,j]-low[i,j]
            weights[j] += mass
            area += mass
            switches += 1
            if low[i,j]==0.:
                spread += slopes[i,j]
            if high[i,j]==1.:
                spread -= slopes[i,j]
        if abs(area-1.)>1.e-10:
            raise ArithmeticError("Incomplete partition")
    return low,high,weights/weights.sum(),spread/(4*n),switches


def amplitude(n,count,scale=1.):
    """Class preserving amplitude matching a stratified bootstrap covariance."""
    return min(float(count),scale*np.sqrt(3.*n*count/(count+1.)))


def integrate(logits,labels,scale=1.):
    """Return exact interval integrals up to floating point operations."""
    y = np.asarray(labels)
    f = np.ascontiguousarray(logits,dtype=float)
    if (f.ndim!=2 or f.shape[1]==0 or y.shape!=(len(f),) or not np.isfinite(f).all()
            or not np.array_equal(np.unique(y),[0,1]) or not np.isfinite(scale) or scale<0):
        raise ValueError("Expected finite scores, nonnegative scale and both classes")
    n = len(y)
    loss = np.logaddexp(0.,(1.-2.*y.astype(float)[:,None])*f)
    avg = loss.mean(axis=0)
    slope = np.empty_like(loss)
    for c in (0,1):
        ids = y==c
        v = loss[ids]
        tau = amplitude(n,len(v),scale)
        slope[ids] = (tau/n)*(v-v.mean(axis=0))
    if not np.isfinite(avg).all() or not np.isfinite(slope).all():
        raise ValueError("Nonfinite loss statistics")
    a,b,w,bound,steps = _intervals(avg,slope)
    regret = float((avg-avg.min())@w)
    if regret>bound+1.e-10*(1.+abs(regret)) or bound< -1.e-10:
        raise ArithmeticError("Excess loss exceeds the integrated bound")
    return Vote(w,avg,slope,a,b,regret,max(0.,bound),steps)


@njit(cache=True)
def _minimize(low,high,vectors):
    """Per row lower convex envelope at 1/2, in the closure of attainable laws."""
    n,k = low.shape
    out = np.zeros(len(vectors))
    for i in range(n):
        for r in range(len(vectors)):
            best = np.inf
            for j in range(k):
                if high[i,j]==0. or low[i,j]>.5:
                    continue
                x = vectors[r,j]
                if high[i,j]>=.5:
                    best = min(best,x)
                for q in range(k):
                    if high[i,q]<=.5 or j==q:
                        continue
                    y = vectors[r,q]
                    # If the cheaper interval crosses 1/2, it already
                    # supplies a constant action with the smaller value.
                    if x<y:
                        a,b = high[i,j],high[i,q]
                    else:
                        a,b = low[i,j],low[i,q]
                    if a<.5<b:
                        best = min(best,x+(y-x)*((.5-a)/(b-a)))
            out[r] += best
    return out/n


def lower(vote,contrasts):
    """Smallest expected linear scores for any continuous row-specific
    transfer laws with conditional mean one half. Each contrast has
    its own adversarial laws. Returns the infimum, including limits.
    """
    coef = np.ascontiguousarray(contrasts,dtype=float)
    if coef.ndim!=2 or coef.shape[1]!=len(vote.weights) or not np.isfinite(coef).all():
        raise ValueError("One finite score per model and contrast")
    return _minimize(vote.low,vote.high,coef)


def stability(vote,contributions,slack=1.e-10):
    """Radius under contamination of the uniform law by mean-preserving laws.

    Each row comprises exact field contributions from the candidate models.
    Return the smallest fraction at which the margin can reach slack in
    the closure. An infinite radius means the whole segment is safe.
    """
    a = np.asarray(contributions,dtype=float)
    if a.ndim!=2 or a.shape[0]<4 or a.shape[1]!=len(vote.weights) or not np.isfinite(a).all():
        raise ValueError("Expected at least four fields by model")
    if not np.isfinite(slack) or slack<0.:
        raise ValueError("Bad margin")
    values = a@vote.weights
    ids = np.argsort(-np.abs(values),kind="stable")
    # Both comparisons for each outsider also enforce the selected sign.
    inside = a[ids[:3]]*np.sign(values[ids[:3]])[:,None]
    outside = a[ids[3:]]
    contrasts = np.vstack([v-u for v in inside for x in outside for u in (x,-x)])
    nominal = contrasts@vote.weights
    worst = lower(vote,contrasts)
    if (worst>nominal+1.e-9*(1.+np.abs(nominal))).any():
        raise ArithmeticError("Invalid mean-law bound")
    if nominal.min()<=slack:
        return 0.
    ids = worst<=slack
    if not ids.any():
        return np.inf
    return float(np.min((nominal[ids]-slack)/(nominal[ids]-worst[ids])))
