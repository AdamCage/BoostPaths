"""Direct, binary-feature root calculation with a fixed base probability of 1/2."""
from typing import NamedTuple

import numpy as np


class RootResult(NamedTuple):
    q: np.ndarray
    shared: np.ndarray
    quadratic: np.ndarray
    z_true: np.ndarray
    z_false: np.ndarray


def _scores(X, y, xi, tau, l2, eta):
    """Unfiltered scores of geometrically admissible columns, one mask at a time."""
    n, p = X.shape
    g = .5 - y
    h = np.full(n, .25)
    sqrt_h = np.sqrt(h)
    G, D = g.sum(), h.sum() + l2

    q = np.full(p, -np.inf)
    z_true, z_false = np.full(p, np.nan), np.full(p, np.nan)
    shared = np.full((len(xi), p), -np.inf)
    quadratic = np.full_like(shared, -np.inf)

    # Full row gradients for the quadratic rule. Each row of xi is one draw.
    perturbed = g + tau*sqrt_h*xi
    perturbed_parent = perturbed.sum(axis=1)
    for j in range(p):
        pos = X[:, j] == 1
        neg = X[:, j] == -1
        if min(np.count_nonzero(pos), np.count_nonzero(neg)) < 10:
            continue
        ht, hf = h[pos].sum(), h[neg].sum()
        if min(ht, hf) < 1.:
            continue
        gt, gf = g[pos].sum(), g[neg].sum()
        dt, df = ht + l2, hf + l2
        q[j] = gt**2/dt + gf**2/df - G**2/D
        z_true[j], z_false[j] = -eta*gt/dt, -eta*gf/df

        # Linear rule uses the original G/D of the child containing each row.
        slope = 2.*(np.where(pos, gt/dt, gf/df) - G/D)*sqrt_h
        shared[:, j] = q[j] + tau*np.einsum("dn,n->d", xi, slope)

        # Re-evaluate the whole gain on perturbed gradients. Reductions have
        # the same row order for every column, including repeated columns.
        gt_draw = np.einsum("dn,n->d", perturbed, pos.astype(float))
        gf_draw = np.einsum("dn,n->d", perturbed, neg.astype(float))
        quadratic[:, j] = gt_draw**2/dt + gf_draw**2/df - perturbed_parent**2/D
    return q, shared, quadratic, z_true, z_false


def conditional(X, y, xi, epsilon=.1, tau=.25, l2=3., eta=.07):
    """Score one balanced root for all supplied noise draws, without refitting leaves.

    X is an (n, p) array with values in {-1, +1}. The binary y must be balanced.
    Every row of xi (draws, n) is shared by all columns. The returned named
    tuple has the original gains q (p,), zero-based shared and quadratic
    winners (draws,), and original leaf logits z_true (+1), z_false (-1) (p,).

    Geometrically invalid splits have q=-inf and undefined logits (NaN).
    If no admissible gain is positive, all winners equal -1. Exact score ties
    go to the first column. At zero width or zero amplitude the choice is
    deterministic even when multiple columns attain the largest original gain.
    """
    X, y = np.asarray(X), np.asarray(y, dtype=float)
    xi = np.ascontiguousarray(xi, dtype=float)
    if X.ndim != 2 or not X.size or not np.isin(X, [-1, 1]).all():
        raise ValueError("Expected a nonempty matrix of -1 and +1")
    if (y.shape != (len(X),) or not np.isin(y, [0, 1]).all()
            or 2*np.count_nonzero(y) != len(X)):
        raise ValueError("Expected one balanced binary label per training row")
    if xi.ndim != 2 or not xi.size or xi.shape[1] != len(X) or not np.isfinite(xi).all():
        raise ValueError("Expected a finite (draws, n) noise matrix")
    if (not np.isfinite([epsilon, tau, l2, eta]).all() or not 0 <= epsilon <= 1
            or tau < 0 or l2 < 0 or not 0 < eta <= 1):
        raise ValueError("Invalid root settings")

    q, shared, quadratic, z_true, z_false = _scores(X, y, xi, tau, l2, eta)
    best = q.max()
    if best <= 0. or epsilon == 0. or tau == 0.:
        winner = np.full(len(xi), q.argmax() if best > 0 else -1, dtype=np.intp)
        return RootResult(q, winner, winner.copy(), z_true, z_false)

    admitted = (q > 0.) & (q >= (1.-epsilon)*best)
    shared[:, ~admitted] = -np.inf
    quadratic[:, ~admitted] = -np.inf
    return RootResult(q, shared.argmax(axis=1), quadratic.argmax(axis=1), z_true, z_false)
