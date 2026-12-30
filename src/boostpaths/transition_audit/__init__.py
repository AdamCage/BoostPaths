"""Separate changes in local values from changes in tree weights on fixed bits."""
from dataclasses import dataclass
from itertools import combinations
from math import log, log1p

import numpy as np

from ..contrast_paths.integral import solve


@dataclass(frozen=True)
class TransitionAudit:
    """Raw steps and an additive decomposition of pure minus bridge.

    All arrays use binary address order, with bit 0 most significant. Each
    component is the net expected update over all contexts for the named bit
    or pair. A bit can occur in multiple contexts. It need not identify a
    unique input column. This decomposition is distinct from feature SHAP.
    """

    pure: np.ndarray
    bridge: np.ndarray
    by_pair: np.ndarray
    by_bit: np.ndarray
    log_ratio: float

    @property
    def direct(self):
        return self.by_pair.sum(axis=(0, 1))

    @property
    def reweighted(self):
        return self.by_bit.sum(axis=0)


def audit(grad, mass, depth, *, ridge=3., power=.5, prior=.65):
    """Explain one conditional Newton update at depth 0 through 6.

    grad and mass are the sums of negative gradients and Hessians in each
    full address. Supply zeros in both arrays for empty addresses. Thresholds
    and statistics are held fixed. No clipping, shrinkage, later rounds or
    final ensemble correction is included. This is a diagnostic reference
    implementation, independent of the training kernel's ternary indexing.
    """
    kwargs = dict(ridge=ridge, power=power, prior=prior)
    pure, p_stats = solve(grad, mass, depth, "pure", **kwargs)
    bridge, b_stats = solve(grad, mass, depth, "bridge", **kwargs)
    g, h = np.asarray(grad, dtype=float), np.asarray(mass, dtype=float)
    n = len(g)
    addresses = np.arange(n)
    bits = tuple(1 << (depth-1-i) for i in range(depth))
    direct = np.zeros((depth, depth, n))
    indirect = np.zeros((depth, n))
    # For state (mask, value), all covered addresses satisfy
    # address & mask == value. Enumerate its children in 0,1 or 00,01,10,11 order.
    cells = {}
    levels = [[] for _ in range(depth+1)]
    for mask in range(n):
        for value in range(n):
            if value & ~mask:
                continue
            key = mask, value
            ids = addresses[(addresses & mask) == value]
            cells[key] = (ids, g[ids].sum(), h[ids].sum())
            levels[mask.bit_count()].append(key)

    # Work in parallel columns [pure, bridge]. Each edge carries the same
    # binary update under both laws or a four-cell update only under pure.
    log_z, edges = {}, {}
    for layer in reversed(levels):
        for key in layer:
            mask, value = key
            log_z[key] = np.zeros(2)
            edges[key] = []
            free = [j for j, b in enumerate(bits) if not b & mask]
            families = []
            for width in (1, 2):
                allowed = []
                for split in combinations(free, width):
                    flags = [bits[j] for j in split]
                    codes = (0, *reversed(flags), sum(flags)) if width==2 else (0, flags[0])
                    children = [(mask | sum(flags), value | code) for code in codes]
                    weights = np.array([cells[c][2] for c in children])
                    if np.any(weights <= 0.):
                        continue
                    signs = (1., -1.) if width==1 else (1., -1., -1., 1.)
                    u = np.asarray(signs) / weights
                    u /= np.linalg.norm(u)
                    t = u @ np.array([cells[c][1] for c in children])
                    curvature = (u*u) @ weights
                    coefficient = power*t / (ridge + power*curvature)
                    log_b = .5*(power*t*coefficient - log1p(power*curvature/ridge))
                    score = sum(log_z[c] for c in children)
                    score[0] += log_b
                    if width==1:
                        score[1] += log_b
                    allowed.append((split, children, u*coefficient, score))
                if allowed:
                    families.append(allowed)
            if not families:
                continue
            total = np.full(2, log1p(-prior))
            for family in families:
                log_prior = log(prior / (len(families) * len(family)))
                for item in family:
                    item[3][:] += log_prior
                    total = np.logaddexp(total, item[3])
                    edges[key].append(item)
            log_z[key] = total

    reach = {key:np.zeros(2) for key in cells}
    reach[0, 0][:] = 1.
    for layer in levels:
        for key in layer:
            for split, children, values, score in edges[key]:
                prob = reach[key] * np.exp(score - log_z[key])
                if len(split)==2:
                    output = direct[split]
                    weight = prob[0]
                else:
                    output = indirect[split[0]]
                    weight = prob[0]-prob[1]
                for child, value in zip(children, values, strict=True):
                    reach[child] += prob
                    output[cells[child][0]] += weight*value

    result = TransitionAudit(pure, bridge, direct, indirect, float(p_stats[3]-b_stats[3]))
    np.testing.assert_allclose(log_z[0, 0], [p_stats[3], b_stats[3]], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(bridge+result.direct+result.reweighted, pure, rtol=1e-9, atol=1e-9)
    return result
