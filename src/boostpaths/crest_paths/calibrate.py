"""Convex calibration over rectangular budgets with a finite robust top-set penalty."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from ..capped_paths.joint import transfers


class RankLoss:
    """Compare every signed selected field with every excluded field under mass transfers."""

    def __init__(self, phi):
        # phi[reference, query, field, budget]
        if (phi.ndim != 4 or phi.shape[0] != 8 or min(phi.shape) == 0
                or phi.shape[2] < 2 or not np.isfinite(phi).all()):
            raise ValueError("Expected finite credits on eight references, at least two fields")
        p = phi.shape[2]
        self.k = k = min(3, p-1)
        self.target = .15/np.sqrt(k)
        self.panel = transfers(4, .10)
        ordinary = phi[:4].mean(0)
        base = ordinary[..., -1]
        scale = np.maximum(.25, np.linalg.norm(base, axis=1))
        self.base = base
        self.phi = np.ascontiguousarray(phi/scale[None, :, None, None])
        self.rows = np.arange(len(base))
        order = np.argsort(-np.abs(base), axis=1, kind="stable")
        self.top, self.rest = order[:, :k], order[:, k:]
        self.sign = np.where(base[self.rows[:, None], self.top] < 0, -1., 1.)
        tail = ordinary[self.rows[:, None], self.rest]/scale[:, None, None]
        tail = tail.reshape(-1, tail.shape[-1])
        self.gram = tail.T @ tail/len(base)

    def separate(self, w):
        """One most violated inequality per query. Never materialize the full matrix."""
        phi = self.phi @ w
        all_values = (self.panel @ phi.reshape(8, -1)).reshape(17, *phi.shape[1:])
        rows = self.rows
        selected = all_values[:, rows[:, None], self.top]*self.sign[None]
        excluded = all_values[:, rows[:, None], self.rest]
        weak, strong = selected.argmin(2), np.abs(excluded).argmax(2)
        margin = selected.min(2)-np.abs(excluded).max(2)
        a = margin.argmin(0)
        lo, hi = weak[a, rows], strong[a, rows]
        first, other = self.top[rows, lo], self.rest[rows, hi]
        left = self.sign[rows, lo]
        right = np.where(excluded[a, rows, hi] < 0, -1., 1.)
        coeff = self.phi[:, rows, other]*right[None, :, None]-self.phi[:, rows, first]*left[None, :, None]
        vectors = np.einsum("nr,rnq->nq", self.panel[a], coeff)
        return self.target-margin[a, rows], vectors


def _positive_cost(x, gradient, diagonal):
    # Maximal reduction of the separable quadratic tangent over the orthant.
    direction = -gradient/diagonal
    direction[1:] = np.maximum(direction[1:], -x[1:])
    return max(0., float(-direction @ (gradient+.5*diagonal*direction)))


def optimize(z, y, mu, groups, penalty=None, *, scale_only=False):
    """Return a feasible intercept change, vector of weights and primal/dual checks.

    The last design column is the unmodified model. Candidate columns and
    the intercept shift are on the centered logit scale.
    """
    z, y, groups = map(np.asarray, (z, y, groups))
    if (z.ndim != 2 or min(z.shape) == 0 or y.shape != (len(z),) or groups.shape != y.shape
            or not np.isfinite(z).all() or not np.isin(y, [0, 1]).all() or not np.isfinite(mu)):
        raise ValueError("Invalid calibration data")
    if scale_only and penalty is not None:
        raise ValueError("Pure scale control has no rank penalty")
    _, counts = np.unique(groups, return_counts=True)
    size = len(z)**2/float(counts @ counts)
    design = z[:, -1:] if scale_only else z
    origin = np.zeros(1+design.shape[1])
    origin[-1] = 1.
    diagonal = np.full(len(origin), 20.)
    diagonal[0], diagonal[-1] = 64., 64.
    lam = .75*np.sqrt(size) if penalty is not None else 0.

    def regular(x):
        b, w = x[0], x[1:]
        f = mu+b+design @ w
        residual = (expit(f)-y)*(size/len(y))
        obj = float(np.logaddexp(0., (1.-2.*y)*f).mean()*size)
        grad = np.r_[residual.sum(), design.T @ residual]
        move = x-origin
        obj += .5*float(move @ (diagonal*move))+16.*(w.sum()-1.)**2
        grad += diagonal*move
        grad[1:] += 32.*(w.sum()-1.)
        if lam:
            line = penalty.gram @ w
            obj += lam*float(w @ line)
            grad[1:] += 2.*lam*line
        return obj, grad

    def audit(x, minor):
        upper, grad = regular(x)
        slack = None
        loss = upper
        if lam:
            w = x[1:]
            violation, rows = penalty.separate(w)
            if minor is None:
                minor = rows
            coefficient = 6.*lam/len(violation)
            positive = np.maximum(violation, 0.)
            lin = np.maximum(penalty.target+minor @ w, 0.)
            loss += coefficient*float(lin @ lin)
            upper += coefficient*float(positive @ positive)
            grad[1:] += (2.*coefficient)*(lin @ minor)
            slack = rows
        lower = loss-_positive_cost(x, grad, diagonal)
        if lower > upper+1.e-8 or not np.isfinite(upper+lower):
            raise ArithmeticError("Inconsistent convex bounds")
        return float(upper), float(lower), slack

    # A finite working set of vector inequalities. Smooth only to find candidates.
    # Bounds are always evaluated against the original unsmoothed objective.
    with threadpool_limits(limits=1):
        start, bottom, row = audit(origin, None)
        chosen, lowest, current = origin.copy(), start, origin.copy()
        loops, evaluations = 0, 0
        cuts = []
        for j in range(24 if lam else 1):
            if lowest-bottom < 1.e-7:
                break
            if lam:
                cuts.append(row)
                a = np.stack(cuts, axis=1)
                temperature = max(1.e-7, 3.e-3*.42**j)

            def smooth(x, details=False):
                obj, grad = regular(x)
                approx = None
                if lam:
                    contrasts = a @ x[1:]+penalty.target
                    offset = contrasts.max(axis=1)
                    raw = np.exp((contrasts-offset[:, None])/temperature)
                    total = raw.sum(axis=1)
                    approx = np.einsum("nc,ncq->nq", raw/total[:, None], a)
                    pos = np.maximum(offset+temperature*np.log(total), 0.)
                    coeff = 6.*lam/len(pos)
                    obj += coeff*float(pos @ pos)
                    grad[1:] += (2.*coeff)*(pos @ approx)
                return approx if details else (obj, grad)

            result = minimize(smooth, current, jac=True, method="L-BFGS-B",
                              bounds=[(None, None)]+[(0., None)]*(len(current)-1),
                              options=dict(maxiter=500, maxls=50, ftol=2.e-15, gtol=1.e-9))
            loops += 1
            evaluations += result.nfev
            current = result.x
            upper, lower, row = audit(current, smooth(current, True))
            bottom = max(bottom, lower)
            if upper < lowest:
                lowest, chosen = upper, current.copy()
            if lowest-bottom < 1.e-5:
                break
    if bottom > lowest+1.e-7:
        raise ArithmeticError("Dual bound exceeds best objective")
    weights = np.zeros(z.shape[1])
    weights[-(len(chosen)-1):] = chosen[1:]
    return float(chosen[0]), weights, dict(start=start, value=lowest, lower=bottom,
        gap=max(0., lowest-bottom), loops=loops, calls=evaluations, effective=size)
