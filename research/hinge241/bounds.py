"""Sharp product-law bounds and extremizing responses for a shared binary router.

Pass threshold exceedance probabilities, not thresholds in model units.
Responses are indexed by increasing upper-tail rank in each branch.
The X and Y inputs must be independent of each other and of the other
player blocks. This helper does not estimate those distributional assumptions.
"""
from dataclasses import dataclass
from numbers import Integral, Real
import numpy as np


@dataclass(frozen=True)
class InteractionBounds:
    correlation: float
    lower: float
    upper: float
    left: tuple
    right: tuple
    minimum: tuple
    maximum: tuple

    def sensitivity(self, references=None):
        """Sharp lower fractions for X of the target alone, then all X values."""
        if references is None:
            c = .25
        elif (isinstance(references, Integral) and not isinstance(references, bool)
              and references > 0):
            c = .25+.5/(1+int(references))
        else:
            raise ValueError("Use a positive number of references or None for the population")
        x = self.lower/(1.-self.lower+c*self.lower)
        return .25*x, c*x


def _breaks(values):
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or p.size == 0 or not np.all((0 < p) & (p < 1)):
        raise ValueError("Supply nonempty vectors of nondegenerate exceedance probabilities")
    return np.r_[0., np.unique(p), 1.]


def _step(grid, p):
    """Centered unit vector for the event U < p, in interval coordinates."""
    return np.where(grid[:-1] < p, np.sqrt(1.-p)/np.sqrt(p),
                    -np.sqrt(p)/np.sqrt(1.-p))


def _basis(grid):
    # Orthonormal contrasts. Column i compares the first i+1 cells with
    # the next one and vanishes on all cells further to the right.
    p, q = grid[1:-1], grid[2:]
    cells = np.arange(grid.size-1)[:,None]
    split = np.arange(1,grid.size-1)
    m = np.where(cells < split, np.sqrt((q-p)/q)/np.sqrt(p), 0.)
    m[split,split-1] = -np.sqrt(p/q)/np.sqrt(q-p)
    return m


def _alignment(x, y):
    common = np.intersect1d(x[1:-1],y[1:-1])
    if common.size:
        return 1., 0., _step(x,common[0]), _step(y,common[0])
    if x[-2] < y[1] or y[-2] < x[1]:
        # Rank one. Compute 1-rho^2 directly even for nearly equal knots.
        p, q = (x[-2],y[1]) if x[-2] < y[1] else (x[1],y[-2])
        a, b = sorted((p,q))
        rho = np.sqrt(a/b)*np.sqrt((1.-b)/(1.-a))
        return rho, (b-a)/b/(1.-a), _step(x,p), _step(y,q)
    # Project out constants *before* selecting singular vectors. Merely
    # subtracting a rank-one term can select a constant for very rare events.
    a, b = _basis(x), _basis(y)
    joint = np.maximum(0., np.minimum(x[1:, None], y[None, 1:])-
                       np.maximum(x[:-1, None], y[None, :-1]))
    u, s, vt = np.linalg.svd(a.T@joint@b, full_matrices=False)
    rho = min(1.,s[0])
    return rho, (1.-rho)*(1.+rho), a@u[:,0], b@vt[0]


def interaction_bounds(pi, p0, p1):
    """Return sharp bounds, branch grids and normalized witnesses.

    pi is the probability of taking branch 1. Each p0 or p1 entry is
    P(Y > threshold). With U uniform from 0 to 1, each bit is represented
    as 1[U < p]. Atom masses are allowed because these events are nested.
    The returned left and right breakpoints include 0 and 1. Each witness
    contains one tuple of values per side, one value per consecutive interval.
    Within each side the witness is centered, with pooled Y variance one.
    """
    if not isinstance(pi, Real) or not 0 < float(pi) < 1:
        raise ValueError("Both branches need positive probability")
    pi = float(pi)
    x, y = _breaks(p0), _breaks(p1)
    rho, gap, left, right = _alignment(x,y)
    cross = -rho*np.sqrt(pi*(1.-pi))
    _, axes = np.linalg.eigh([[pi,cross],[cross,1.-pi]])
    high = .5*(1.+np.hypot(1.-2.*pi,2.*cross))
    low = pi*(1.-pi)*gap/high

    def witness(i):
        first = axes[0,i]*left/np.sqrt(1.-pi)
        second = axes[1,i]*right/np.sqrt(pi)
        return tuple(map(float,first)),tuple(map(float,second))

    return InteractionBounds(float(rho), float(low), float(high), tuple(map(float,x)),
                             tuple(map(float,y)), witness(0), witness(1))
