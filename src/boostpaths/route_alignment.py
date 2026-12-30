"""Adapt the internal sign thresholds of a proposed higher-order split.

Only a bounded pilot sees labels. The winning map enters the usual routing
competition. This module does not select a leaf increment or see validation rows.
"""
from math import comb, log
import numpy as np

from .bit_screen import packed, scores, subsets
from .direction_kernel import njit


@njit(cache=True)
def _gain(gs,hs,g,h,ridge):
    """Newton score after profiling out the common intercept."""
    return (gs-g*hs/h)**2/(max(0.,h-hs*hs/h)+ridge)


@njit(cache=True)
def refine(grid,sizes,cols,rows,grad,hess,cuts,ridge,passes):
    """Coordinate ascent over integer thresholds using one histogram per coordinate."""
    cuts = cuts.copy()
    g = grad[rows].sum()
    h = hess[rows].sum()
    signs = np.ones(len(rows))
    gs,hs = 0.,0.
    for j,i in enumerate(rows):
        for u,c in enumerate(cols):
            if grid[c,i]<cuts[u]:
                signs[j] *= -1.
        gs += grad[i]*signs[j]
        hs += hess[i]*signs[j]
    best = _gain(gs,hs,g,h,ridge)
    for _ in range(passes):
        changed = False
        for u,c in enumerate(cols):
            n = sizes[c]
            if n<=2:
                continue
            hist = np.zeros((n,2))
            gt,ht = 0.,0.
            for j,i in enumerate(rows):
                b = grid[c,i]
                other = -signs[j] if b<cuts[u] else signs[j]
                dg,dh = other*grad[i],other*hess[i]
                hist[b,0] += dg
                hist[b,1] += dh
                gt += dg
                ht += dh
            at = cuts[u]
            margin = max(1,n//8)
            for k in range(1,n-margin+1):
                gt -= 2.*hist[k-1,0]
                ht -= 2.*hist[k-1,1]
                if k>=margin:
                    value = _gain(gt,ht,g,h,ridge)
                    if value>best+1.e-10:
                        best,at = value,k
            if at!=cuts[u]:
                for j,i in enumerate(rows):
                    b = grid[c,i]
                    if (b<at)!=(b<cuts[u]):
                        signs[j] *= -1.
                cuts[u] = at
                changed = True
        if not changed:
            break
    return best,cuts


def shortlist(grid,coords,cols,rows,g,h,ridge):
    """Two high-scoring triples and quadruples per anchor, where available."""
    d = len(cols)
    terms = subsets(d)
    cut = comb(d,2)
    mid = cut+comb(d,3)
    for target in (8,5,11):
        shifted = coords if target==8 else coords+(8-target)
        values = scores(*packed(grid,shifted,cols,rows,g,h),terms,len(rows),ridge)
        for k,lo,hi in ((3,cut,mid),(4,mid,len(terms))):
            if hi>lo:
                v = values[lo:hi].copy()
                for _ in range(min(2,hi-lo)):
                    j = np.argmax(v)
                    yield cols[terms[lo+j,:k]],target
                    v[j] = -1.


def align(grid,sizes,coords,cols,rows,g,h,ridge,mode):
    """Return a fitted coordinate grid or the original object if unmodified."""
    if mode not in ("off","coarse","refine"):
        raise ValueError("Invalid alignment mode")
    d = len(cols)
    if mode=="off" or d<3 or len(rows)<64:
        return coords
    check = rows[:2048]
    # The search charge is a heuristic in Newton units, not a significance test.
    best = 3.*log(1.+3.*(comb(d,3)+comb(d,4)))
    winner = None
    for subset,target in shortlist(grid,coords,cols,rows[:512],g,h,ridge):
        cuts = np.array([np.searchsorted(coords[c,:sizes[c]],target) for c in subset])
        if np.any((cuts==0)|(cuts==sizes[subset])):
            continue
        value,cuts = refine(grid,sizes,subset,check,g,h,cuts,ridge,2 if mode=="refine" else 0)
        if value>best:
            winner = subset,cuts
            best = value
    if winner is None:
        return coords
    # Rescale each side separately. Only the sign boundary is forced.
    result = coords.copy()
    for c,k in zip(*winner,strict=True):
        n = sizes[c]
        if np.searchsorted(coords[c,:n],8)==k:
            continue
        result[c,:k] = (2*np.arange(k)+1)*4//k
        result[c,k:n] = 8+(2*np.arange(n-k)+1)*4//(n-k)
    return coords if np.array_equal(result,coords) else result
