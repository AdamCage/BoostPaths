"""Reference solution of the continuous entropy problem on fixed logits.

This numerical supplement was added after the forecast run. It is not a
four-tuple approximation, does not pick the input paths or refit them, and
does not participate in the benchmark. A gradient at any point supplies
an entropy upper bound independently of inner-solver optimality.
"""
from dataclasses import dataclass
from math import isfinite, log, sqrt
from numbers import Real

import numpy as np
from scipy.special import expit, logsumexp

from boostpaths.paired_paths.weights import entropy
from boostpaths.scale_paths.weights import mix


@dataclass(frozen=True)
class Solution:
    weights: np.ndarray
    multiplier: float
    ceiling: float
    loss: float
    entropy: float
    upper: float
    steps: int

    @property
    def tv_bound(self):
        return min(1.,sqrt(.5*max(0.,self.upper-self.entropy)))


def solve(logits,y,slack):
    """Match the single-path ceiling, without a tuple grid or the test labels.

    For strictly feasible finite data of ordinary scale the returned point is
    feasible up to rounding. Bounds are floating-point diagnostics, not
    interval arithmetic. Ill-conditioned or unresolvable inputs raise.
    """
    z = np.asarray(logits,dtype=float)
    y = np.asarray(y,dtype=float)
    if z.ndim!=2 or not z.size or not np.isfinite(z).all():
        raise ValueError("Expected finite nonempty validation logits")
    n,p = z.shape
    if y.shape!=(n,) or not np.isin(y,[0.,1.]).all():
        raise ValueError("Expected a binary label for every row")
    if isinstance(slack,bool) or not isinstance(slack,Real) or not isfinite(slack) or slack<=0.:
        raise ValueError("A positive allowance above the best vertex is required")
    a = z*(1.-2.*y[:,None])
    best = float(np.logaddexp(0.,a).mean(0).min())
    cap = best+float(slack)
    if not best<cap<float("inf"):
        raise ValueError("Ceiling is not representable above the best loss")
    u = np.full(p,1./p)
    loss = float(np.logaddexp(0.,a@u).mean())
    if loss<=cap:
        return Solution(u,0.,cap,loss,log(p),log(p),0)

    # At t>0, mix minimizes sum of losses + n/t times KL to uniform.
    # L(w(t)) decreases. The active dual root is at most log(p)/slack.
    def at(t,steps):
        w = mix(z,y,u,n/t)
        v = a@w
        risk = float(np.logaddexp(0.,v).mean())
        prob = expit(v)
        g = a.T@prob/n
        center = g-g.min()
        upper = t*(cap-risk+w@center)+logsumexp(-t*center)
        h = entropy(w)
        sol = Solution(w,t,cap,risk,h,float(upper),steps)

        # Sg from the tangent precision, without division by small weights.
        # D D' = diag(w) - w w', with D = (I - w 1') diag(sqrt(w)).
        d = (np.eye(p)-w[:,None])*np.sqrt(w)
        b = a@d
        hessian = b.T@((prob*expit(-v))[:,None]*b)/n
        x = d.T@center
        rate = float(x@np.linalg.solve(np.eye(p)+t*hessian,x))
        return sol,rate

    low,high = 0.,log(p)/float(slack)
    t = min(1.,high)
    for step in range(1,81):
        point,rate = at(t,step)
        residual = point.loss-cap
        if residual<=0.:
            gap = point.upper-point.entropy
            if gap< -1.e-10:
                raise ArithmeticError("Inconsistent entropy bound")
            if gap<=1.e-11:
                # Do not advertise a zero distance on the basis of cancellation.
                guard = 64*np.finfo(float).eps*max(1.,point.entropy)
                return Solution(point.weights,t,cap,point.loss,point.entropy,
                                max(point.upper,point.entropy)+guard,step)
            high = t
        else:
            low = t
        new = t+residual/rate if rate>0. else float("inf")
        if not low<new<high or new==t:
            new = .5*(low+high)
        if new==low or new==high:
            break
        t = new
    raise ArithmeticError("Could not certify the constrained solution at this precision")


if __name__=="__main__":
    from research.paired242.asymptotic import design
    for p in (2,3):
        case = design(p)
        sol = solve(case.logits,case.labels,case.slack)
        np.testing.assert_allclose(sol.weights,case.weights,rtol=0.,atol=2.e-10)
        print(p,sol)
