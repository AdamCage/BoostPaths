"""High-precision recovery for an unsuccessful affine-logit optimization."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


def refine(z, y, initial=None):
    """Solve both KKT equations for the same ridge objective by nested scalar roots.

    At each slope the offset equation is strictly increasing with a root inside
    [-n/8,n/8]. The profiled slope derivative is strictly increasing as well
    by strong convexity. A nonnegative derivative at zero selects the boundary.
    """
    z, y = np.asarray(z, float), np.asarray(y, float)
    if z.ndim != 1 or not z.size or y.shape != z.shape or not np.isfinite(z).all() or not np.isin(y, [0.,1.]).all():
        raise ValueError("Invalid binary calibration data")
    limit = len(y)/8.+1.

    def offset(a):
        return brentq(lambda b: (expit(a*z+b)-y).sum()+8*b, -limit, limit, xtol=1.e-14)

    def slope(a):
        return (expit(a*z+offset(a))-y) @ z+8*(a-1.)

    upper = 2.+np.abs(z).sum()/8.
    if initial is not None and 0 < initial[0] < upper and slope(initial[0]) > 0:
        upper = initial[0]
    a = 0. if slope(0.) >= 0 else brentq(slope, 0., upper, xtol=1.e-14)
    b = offset(a)
    err = expit(a*z+b)-y
    da = err @ z+8*(a-1.)
    if max(abs(err.sum()+8*b), abs(da) if a > 0 else max(0., -da)) > 1.e-8:
        raise RuntimeError("Affine calibration KKT residual is too large")
    return np.array([a, b])
