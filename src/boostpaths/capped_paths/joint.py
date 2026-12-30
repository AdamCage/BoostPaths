"""Worst-case signed top-k contrast over two simultaneous perturbations."""
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral

import numpy as np

from .certificate import first_boundary


@dataclass(frozen=True)
class JointBoundary:
    lower: float
    upper: float
    weights: np.ndarray | None
    correction: np.ndarray | None
    selected: int | None
    challenger: int | None
    direction: int
    solved: int
    contrasts: int
    gap: float


def transfers(m, fraction, baseline=None):
    """Sufficient extreme designs for transferring at most one anchor's mass.

    First m references initially have mass 1/m each, last m have zero.
    An optional vector of *fixed nominal scores* defines a moment equality.
    Build directions with one donor and one receiver, or a mixture of two
    donors or receivers whose means agree. Integer comparisons avoid a
    tolerance decision for equal stored scores.
    """
    if (isinstance(m,bool) or not isinstance(m,Integral) or m<1 or
            not np.isfinite(fraction) or not 0<=fraction<=1./m):
        raise ValueError("Expected a positive panel size and 0 <= mass <= 1/m")
    q = np.r_[np.full(m,1./m),np.zeros(m)]
    result = [q]
    if baseline is not None:
        raw = np.asarray(baseline,dtype=float)
        if raw.shape!=(2*m,) or not np.isfinite(raw).all():
            raise ValueError("Expected one fixed score per reference")
        ratios = [float(t).as_integer_ratio() for t in raw]
        scale = max(j for _,j in ratios)
        b = [i*(scale//j) for i,j in ratios]
    else:
        b = [0]*(2*m)
    if not fraction:
        return np.array(result)
    left,right = range(m),range(m,2*m)
    for i in left:
        for j in right:
            if b[i]==b[j]:
                new = q.copy()
                new[i] -= fraction
                new[j] += fraction
                result.append(new)
    for single,pairs,step in ((left,right,fraction),(right,left,-fraction)):
        for i in single:
            for j,k in combinations(pairs,2):
                if not min(b[j],b[k])<b[i]<max(b[j],b[k]):
                    continue
                new = q.copy()
                new[i] -= step
                new[j] += step*((b[k]-b[i])/(b[k]-b[j]))
                new[k] += step*((b[i]-b[j])/(b[k]-b[j]))
                result.append(new)
    return np.array(result)


def joint_boundary(raw,y,x,theta,phi,*,fraction=0.,baseline=None,k=3,slack=1.e-10):
    """Minimum validation objective cost to lose the deployed signed top k.

    phi[reference,field,component] gives the uncalibrated attribution of
    (total change, first pair, descendants). The explained intercept and
    its correction have zero field attribution. Baseline, when supplied,
    is frozen to the deployed logits even when theta changes.
    """
    f = np.asarray(phi,dtype=float)
    a = np.asarray(theta,dtype=float)
    if (a.shape!=(4,) or not np.isfinite(a).all() or f.ndim!=3 or f.shape[0]%2 or
            f.shape[2]!=3 or not np.isfinite(f).all() or not np.isfinite(slack)
            or slack<0 or not isinstance(k,Integral) or isinstance(k,bool)
            or not 0<k<f.shape[1]):
        raise ValueError("Invalid components, top k or slack")
    q = transfers(len(f)//2,fraction,baseline)
    means = (q@f.reshape(len(f),-1)).reshape(len(q),-1,3)
    weights = np.array([1.+a[1],a[2],a[3]])
    scores = means[0]@weights
    order = np.argsort(-np.abs(scores),kind="stable")
    selected,others = order[:k],order[k:]
    signs = np.where(scores[selected]>=0.,1.,-1.)
    # Compare each selected field with both signs of each outsider.
    v = means[:,selected]*signs[None,:,None]
    u = means[:,others,None]*np.array([1.,-1.])[None,None,:,None]
    diffs = v[:,:,None,None,:]-u[:,None,:,:,:]
    rows = diffs.reshape(-1,3)
    c = rows[:,0]-slack
    h = np.column_stack((np.zeros(len(c)),rows))
    cert = first_boundary(raw,y,x,c,h)
    if cert.index is None:
        return JointBoundary(cert.lower,cert.upper,None,None,None,None,0,cert.solved,len(c),np.inf)
    r,i,j,s = np.unravel_index(cert.index,diffs.shape[:-1])
    gap = float(c[cert.index]+h[cert.index]@cert.witness)
    return JointBoundary(cert.lower,cert.upper,q[r],cert.witness,int(selected[i]),
                         int(others[j]),1-2*int(s),cert.solved,len(c),gap)
