"""One-dimensional envelope for selectively pooled Newton jumps.

Each participating parent contributes max(0, height - weight*(x-center)**2).
Height is the best possible gain *above* its fallback. A strict improvement
over zero buys participation. Endpoints are continuous upward kinks.
"""
import math
import numpy as np
from ..direction_kernel import njit


@njit(cache=True)
def _sweep(count, center, height, weight, events, owners, cutoff):
    """Maintain the active quadratic in centered form. Return (gain, location).

    A reduction tree combines active parabolas without subtracting nearly
    equal sufficient statistics when an interval closes. The owners array
    stores the total weight, maximizing point and height of each subtree.
    """
    if count==0:
        return 0.,0.
    if count==1:
        return height[0],center[0]
    for j in range(count):
        radius = math.sqrt(height[j]/weight[j])
        events[2*j] = center[j]-radius
        events[2*j+1] = center[j]+radius
    order = np.argsort(events[:2*count],kind="mergesort")
    owners[:2*count,:].fill(0.)
    best,where = 0.,0.
    remaining = 0.
    for j in range(count):
        remaining += height[j]
    for idx in order:
        j = idx//2
        k = count+j
        if idx%2:
            remaining -= height[j]
            if remaining<=max(best,cutoff):
                break
            owners[k,0],owners[k,1],owners[k,2] = 0.,0.,0.
        else:
            owners[k,0],owners[k,1],owners[k,2] = weight[j],center[j],height[j]
        while k>1:
            k //= 2
            a,b = 2*k,2*k+1
            if owners[b,0]>owners[a,0]:
                a,b = b,a
            u,v = owners[a,0],owners[b,0]
            total = u+v
            owners[k,0] = total
            if v==0.:
                owners[k,1],owners[k,2] = owners[a,1],owners[a,2]
            else:
                d = owners[b,1]-owners[a,1]
                owners[k,1] = owners[a,1]+d*(v/total)
                owners[k,2] = owners[a,2]+owners[b,2]-d*d*((u/total)*v)
        # Even if the vertex is outside the current interval, its height
        # lower-bounds the maximum: dropping negative terms only helps.
        # An active set of a global optimum is encountered in this sweep.
        if owners[1,2]>best:
            best,where = owners[1,2],owners[1,1]
    return best,where


def optimum(centers,heights,weights):
    """Maximize a sum of clipped concave parabolas, returning value and point."""
    u,h,w = (np.asarray(v,dtype=np.float64) for v in (centers,heights,weights))
    if (u.ndim!=1 or u.shape!=h.shape or u.shape!=w.shape or
            not all(np.isfinite(v).all() for v in (u,h,w)) or np.any(w<=0.)):
        raise ValueError("Expected finite vectors with positive weights")
    use = h>0.
    n = int(use.sum())
    score,beta = _sweep(n,u[use],h[use],w[use],np.empty(2*n),np.empty((2*n,3)),0.)
    return float(score),float(beta)
