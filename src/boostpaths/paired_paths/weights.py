"""Entropy-constrained selection of ordered tuples of logit trajectories."""
from functools import lru_cache
from itertools import combinations_with_replacement
from math import factorial, prod

import numpy as np
from scipy.special import expit, softmax, xlogy

from ..scale_paths.weights import mix
from ..stable_duo import entropy_weights


def entropy(w):
    return float(-xlogy(w,w).sum())


@lru_cache(maxsize=12)
def grid(size, k):
    """Fractions in each bag and multiplicities under an ordered draw."""
    if k not in (1, 2, 4) or size not in range(1,7):
        raise ValueError("Expected 1 to 6 paths and tuple length 1, 2 or 4")
    counts = np.asarray([np.bincount(b,minlength=size)
                         for b in combinations_with_replacement(range(size), k)])
    mass = np.array([factorial(k)//prod(map(factorial,x)) for x in counts],float)
    freq = counts/k
    mass.flags.writeable = freq.flags.writeable = False
    return freq,mass


def tuple_losses(logits, y, k):
    z = np.asarray(logits, float)
    target = np.asarray(y,float)
    if z.ndim!=2 or not z.size or not np.isfinite(z).all():
        raise ValueError("Invalid path logits")
    if target.shape!=(len(z),) or not np.isin(target,[0,1]).all():
        raise ValueError("Invalid labels")
    freq,_ = grid(z.shape[1], k)
    # Bound temporary storage even for large validation sets. The sign trick
    # retains tiny losses for correct classifications with large margins.
    totals = np.zeros(len(freq))
    for a in range(0,len(z),2048):
        signed = z[a:a+2048]*(1.-2.*target[a:a+2048,None])
        v = signed@freq.T
        np.logaddexp(v,0.,out=v)
        totals += v.sum(axis=0)
    return totals/len(z)


def _tilt(energy, multiplicity, feasible):
    """Least tilt meeting an upper bound on loss or entropy."""
    gap = energy-energy.min()
    coeff = multiplicity/multiplicity.sum()
    if feasible(coeff) or not gap.max():
        return coeff
    logm = np.log(multiplicity)
    scale = gap/gap.max()

    def tilted(t):
        return softmax(logm-t*scale)

    lo, hi = 0., 1.
    while not feasible(tilted(hi)):
        lo, hi = hi, 2.*hi
        if not np.isfinite(hi):
            raise ArithmeticError("No feasible finite tilt")
    for _ in range(64):
        mid = (lo+hi)*.5
        if feasible(tilted(mid)):
            hi = mid
        else:
            lo = mid
    return tilted(hi)


def collapse(losses, size, k, ceiling):
    """Maximize ordered entropy, return marginal weights and bag probabilities."""
    freq, mult = grid(size,k)
    values = np.asarray(losses,float)
    if (values.shape!=mult.shape or not np.isfinite(values).all() or
            not np.isfinite(ceiling) or ceiling<values.min()):
        raise ValueError("Invalid or infeasible tuple loss bound")
    gap = values-values.min()
    if ceiling==values.min():
        q = mult*(gap==0.)
        q /= q.sum()
    else:
        q = _tilt(values,mult,lambda q: q@gap <= ceiling-values.min())
    if np.array_equal(q,mult/mult.sum()):
        return np.full(size,1./size),q
    w = q@freq
    return w/w.sum(),q


def match(losses, level):
    """Singleton Gibbs law with the same marginal entropy as the lifted rule."""
    best = losses==losses.min()
    if level <= np.log(best.sum())+1.e-14:
        return best/best.sum()
    if level >= np.log(len(losses))-1.e-14:
        return np.full(len(losses),1./len(losses))
    return _tilt(losses,np.ones(len(losses)),lambda q: entropy(q)<=level)


def select(z, y, single, slack, rule):
    """Scores and optional tuple certificates. All losses refer to inner validation."""
    single = np.asarray(single,float)
    count = len(single)
    prior = entropy_weights(single,slack)
    k = {"pair":2, "four":4, "tight":4, "matched":4}.get(rule,1)
    costs = single if k==1 else tuple_losses(z,y,k)
    ceiling = float((costs if rule=="tight" else single).min()+slack)
    if k>1:
        w,q = collapse(costs,count,k,ceiling)
        if rule=="matched":
            w = match(single,entropy(w))
            k, q, costs = 1, w, single
    elif rule=="single":
        q = w = prior
    elif rule=="stack":
        q = w = mix(z,y,prior,4.)
    elif rule=="uniform":
        q = w = np.full(count,1./count)
    else:
        raise ValueError("Unknown combination rule")
    _, mult = grid(count,k)
    score = z@w
    average = float(np.mean(np.logaddexp(0.,(1.-2.*y)*score)))
    expected = float(q@costs)
    if rule in ("single","pair","four","tight") and expected > ceiling+1.e-12:
        raise ArithmeticError("Tuple loss exceeded its budget")
    if not average <= expected+1.e-12 <= float(single@w)+2.e-12:
        raise ArithmeticError("Invalid convexity certificate")
    stats = dict(k=k, best=float(costs.min()), expected=expected, loss=average,
                 linear=float(single@w), top=float(w.max()), effective=float(1./(w@w)),
                 entropy=entropy(w), rate=(entropy(q)+float(q@np.log(mult)))/k)
    gradient = (expit(score)-y)@z if rule=="stack" else None
    return w, prior, stats, costs, gradient
