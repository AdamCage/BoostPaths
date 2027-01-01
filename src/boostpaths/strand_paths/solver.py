"""Variance components and empirical ridge penalties for categorical tables."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

RIDGE = .02


def _lower(x, g, penalty, positive=True):
    """Minimum of the separable quadratic tangent relative to the current point."""
    d = -g/penalty
    if positive:
        d = np.maximum(d, -x)
    return float(d @ (g+.5*penalty*d))


def components(gram, rhs, p, *, diagonal=False):
    """Fit nonnegative components in probability-squared units.

    Use a fixed 2.5 working noise units for the L1 penalty. The scale uses
    empirical prevalence, so this is not a family-wise error threshold.
    """
    gram, rhs = np.asarray(gram, float), np.asarray(rhs, float)
    if (rhs.ndim != 1 or gram.shape != (len(rhs), len(rhs)) or not 0 <= p <= 1
            or not np.isfinite(gram).all() or not np.isfinite(rhs).all()
            or not np.allclose(gram, gram.T, atol=1e-8, rtol=1e-12)):
        raise ValueError("Invalid pairwise moments or prevalence")
    q = np.sqrt(np.maximum(0., gram.diagonal()))
    use = q > 1.e-3
    scale = q[use]
    charge = float(2.5*np.sqrt(2.)*p*(1.-p))
    linear = rhs[use]/scale-charge
    with threadpool_limits(limits=1):
        a = (np.eye(len(scale)) if diagonal else
             gram[np.ix_(use, use)]/np.outer(scale, scale))
        if a.size:
            a = (a+a.T)*.5
            a.flat[::len(scale)+1] += RIDGE

        def value(t):
            r = a @ t
            return float(t @ (.5*r-linear)), r-linear

        point = np.maximum(0., linear)/(1.+RIDGE)
        if not diagonal and point.any():
            fit = minimize(value, np.zeros_like(point), jac=True, method="L-BFGS-B",
                           bounds=[(0., None)]*len(point),
                           options=dict(ftol=5.e-15, gtol=1.e-10, maxiter=1000, maxls=50))
            point = np.maximum(fit.x, 0.)
        point[point < 1.e-9] = 0.
        obj, grad = value(point)
        if not np.isfinite(obj) or obj > 1.e-8:
            raise ArithmeticError("Component fit failed to improve on zero")
        gap = max(0., -_lower(point, grad, RIDGE))
        theta = np.zeros_like(q)
        theta[use] = point/scale
        return theta, dict(eligible=int(use.sum()), active=int((point > 0).sum()),
                           charge=charge, value=obj, gap=gap)


def logit_tables(codes, sizes, y, g, theta, prior):
    """Fit the working random-effects logit with a strictly convex ridge.

    Table parameters use a diagonal change of variable for conditioning.
    Return effects on the original logit scale, with no intercept included.
    """
    from scipy.sparse import csr_matrix
    active = np.flatnonzero(theta > 0)
    n = len(y)
    w = 1./np.bincount(g)[g]
    initial = float(np.log(prior/(1.-prior)))
    h = prior*(1.-prior)
    sizes = np.asarray(sizes, dtype=np.int64)[active]
    offsets = np.r_[1, 1+np.cumsum(sizes)]
    indices = np.empty((n, 1+len(active)), dtype=np.int32)
    indices[:, 0] = 0
    indices[:, 1:] = codes[:, active]+offsets[:-1]
    design = csr_matrix((np.ones(indices.size), indices.ravel(),
                         np.arange(n+1, dtype=np.int64)*indices.shape[1]),
                        shape=(n, offsets[-1]))
    variance = np.minimum(9., theta[active]/(h*h))
    ridge = np.r_[.05, np.repeat(1./variance, sizes)]
    count = design.T @ w
    center = count/w.sum()
    center[0] = 0.
    rescale = 1./np.sqrt(ridge+h*count*(1.-center))
    penalty = ridge*rescale**2

    def value(x):
        beta = rescale*x
        f = initial+design @ beta-center @ beta
        obj = float(w @ np.logaddexp(0., (1.-2.*y)*f)+.5*x @ (penalty*x))
        residual = w*(expit(f)-y)
        grad = rescale*(design.T @ residual-center*residual.sum())+penalty*x
        return obj, grad

    with threadpool_limits(limits=1):
        origin = np.zeros_like(penalty)
        fit = minimize(value, origin, method="L-BFGS-B", jac=True,
                       options=dict(ftol=5.e-13, gtol=1.e-9, maxiter=500, maxls=40))
        point = fit.x
        obj, grad = value(point)
        gap = max(0., -_lower(point, grad, penalty, False))
        start = value(origin)[0]
        if not np.isfinite(obj+gap) or obj > start+1.e-8:
            raise ArithmeticError("Table fit failed")
    beta = point*rescale
    tables = {int(i): beta[a:b].copy() for i, a, b in zip(active, offsets[:-1], offsets[1:], strict=True)}
    return tables, dict(start=start, value=obj, gap=gap, steps=int(fit.nit),
                        intercept=float(initial+beta[0]-center @ beta), cells=int(len(beta)-1))
