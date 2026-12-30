"""Controlled comparison of centered and frozen pilot contrasts inside boosting."""
from numbers import Integral

import numpy as np
from scipy.special import expit

from .adaptive_kernel import _advance, _check, _leaders, moments
from .adaptive_split import AdaptiveSplitBoost, AdaptiveTree, _maps
from .contrast_kernel import bin_columns
from .direction_kernel import njit


@njit(cache=True)
def offset_gain(x, ids, width, j, t, a, b, g, h, ridge):
    """Difference Q_B(f_A) - Q_B(f_B) due solely to a fixed pilot center."""
    state = np.zeros((2, width, 4))
    for block in range(2):
        for i in (a if block == 0 else b):
            side = 2*int(x[j, i] > t)
            state[block, ids[i], side] += g[i]
            state[block, ids[i], side+1] += h[i]
    change = 0.
    for k in range(width):
        al, ah, ar, aw = state[0, k]
        bl, bh, br, bw = state[1, k]
        if ah+aw > 0. and bh+bw > 0.:
            u, v = moments(al, ah, ar, aw)
            c = min(8., max(-8., u/(v+ridge)))
            diff = c*(bw/(bh+bw)-aw/(ah+aw))
            change += diff*(bl+br)-.5*diff*diff*(bh+bw)
    return change


@njit(cache=True)
def refine(grid, counts, features, a, b, g, h, ridge, depth, penalty,
           shrink, cols, arity, selection, stop, support):
    """No proposal pairs or reused maps. Each eligible family gets one nominee."""
    ids = np.zeros(len(g), np.int32)
    used = np.zeros(grid.shape[0], np.bool_)
    chosen = np.empty((depth, 2), np.int64)
    stats = np.empty((depth, 4))
    values = np.zeros(1 << depth)
    score, mass = 0., ridge
    for block in range(2):
        for i in (a if block == 0 else b):
            score += g[i]
            mass += h[i]
    values[0] = score/mass
    screen = np.concatenate((a, b)) if selection == 3 else a
    done = 0
    for level in range(depth):
        width = 1 << level
        leaders = _leaders(grid, counts, ids, width, features, screen, g, h, ridge,
                           used, support, cols, arity)
        j, t = -1, -1
        gain, factor = -np.inf, 0.
        delta = np.empty(2*width)
        stats[level, :2] = -np.inf
        for family in range(2):
            v, w = leaders[family]
            if v < 0:
                continue
            z, k, change = _check(grid, ids, width, v, w, a, b, g, h, ridge, True, shrink)
            if selection == 1:
                z += offset_gain(grid, ids, width, v, w, a, b, g, h, ridge)
            elif selection >= 2:
                # Selection on the screen only. Keep the same pooled leaf rule in every arm.
                z = _check(grid, ids, width, v, w, screen, screen[:0], g, h, ridge, False, 0.)[0]
                z *= len(b)/len(screen)
            z -= penalty*(arity[v]-1)
            stats[level, family] = z
            if z > gain:
                gain, j, t, factor, delta = z, v, w, k, change
        if j < 0 or (stop and gain <= 0.):
            break
        for k in range(arity[j]):
            col = cols[j, k]
            if not used[col]:
                used[col] = True
                support -= 1
        chosen[level, 0], chosen[level, 1] = j, t
        stats[level, 2], stats[level, 3] = gain, factor
        for k in range(width-1, -1, -1):
            old = values[k]
            values[2*k] = old+delta[2*k]
            values[2*k+1] = old+delta[2*k+1]
        _advance(ids, grid, j, t, a)
        _advance(ids, grid, j, t, b)
        done += 1
    return chosen[:done].copy(), np.clip(values[:1 << done], -4., 4.), stats[:done].copy()


CHOICES = ("profile", "fixed", "proposal", "dictionary")


class TransferSplitBoost(AdaptiveSplitBoost):
    """Compare proposal and comparison blocks in a common multivariate dictionary.

    By default redraw a 70/30 partition per step. If pilot_size is given, use
    exactly the first pilot_size rows as A, the remainder as comparison B.
    This ordered mode is for designed shifts. It disallows early stopping.
    Both blocks contribute to final leaf updates in all selection modes.
    """

    def __init__(self, *, n_estimators=160, depth=4, learning_rate=.10, l2=2.,
                 mode="single", selection="profile", stop=False, penalty=.35, shrink=.65,
                 pilot_size=None, patience=50, random_state=0):
        super().__init__(n_estimators=n_estimators, depth=depth, learning_rate=learning_rate,
                         l2=l2, mode=mode, penalty=penalty, guard=True, shrink=shrink,
                         replay=False, patience=patience, random_state=random_state)
        self.selection = selection
        self.stop = stop
        self.pilot_size = pilot_size

    def _check(self):
        super()._check()
        if (self.selection not in CHOICES or self.mode not in ("axis", "single")
                or not isinstance(self.stop, (bool, np.bool_))):
            raise ValueError("Invalid comparison")
        if self.pilot_size is not None and (isinstance(self.pilot_size, bool)
                or not isinstance(self.pilot_size, Integral) or self.pilot_size < 4):
            raise ValueError("Expected at least four pilot rows")
        return self.mode

    def _grow(self, x, y, length, mode, valid):
        n = len(x)
        if self.pilot_size is not None and (valid is not None or n-self.pilot_size < 4):
            raise ValueError("Ordered selection requires four comparison rows and no validation split")
        center, scale = np.median(x, axis=0), x.std(axis=0)
        if (not np.isfinite(scale).all() or not np.isfinite(center).all() or
                np.any((scale == 0.) & (x.max(axis=0) != x.min(axis=0)))):
            raise ValueError("Rescale features before fitting")
        scale[scale == 0.] = 1.
        end = center == x.max(axis=0)
        center[end] = .5*x.min(axis=0)[end]+.5*center[end]
        z = np.ascontiguousarray((x-center)/scale)
        if not np.isfinite(z).all():
            raise ValueError("Invalid standardized features")
        bins, cuts = bin_columns(z, 48)
        active = np.flatnonzero([len(c) for c in cuts])
        intercept = float(np.log((y.sum()+.5)/((1-y).sum()+.5)))
        f = np.full(n, intercept)
        if valid is not None:
            vx, vy = valid
            vz = np.ascontiguousarray((vx-center)/scale)
            if not np.isfinite(vz).all():
                raise ValueError("Invalid validation values")
            vf = np.full(len(vx), intercept)
        rng, _, _, features, more = map(np.random.default_rng, np.random.SeedSequence(self.random_state).spawn(5))
        self.proposals_ = []
        grid, thresholds, sizes, kind, arity, cols, weights, pool, _ = _maps(
            z, bins, cuts, active, more, [], mode)
        trees, losses, best = [], [], 0
        m = min(n, 16384)
        if self.pilot_size is not None:
            a = np.arange(self.pilot_size)
            b = np.arange(self.pilot_size, n)
        for t in range(length):
            if self.pilot_size is None:
                rows = rng.choice(n, m, replace=False)
                a, b = rows[:int(.7*m)], rows[int(.7*m):]
            p = expit(f)
            g, h = y-p, np.maximum(p*(1-p), 1e-6)
            axes = features.permutation(active)[:max(1, int(np.ceil(.9*len(active))))]
            challengers = more.choice(pool, min(len(pool), 24), replace=False)
            candidates = np.concatenate((axes, challengers))
            chosen, values, stats = refine(
                grid, sizes, candidates, a, b, g, h, float(self.l2), self.depth, float(self.penalty),
                float(self.shrink), cols, arity, CHOICES.index(self.selection), self.stop, 8)
            ids = chosen[:, 0]
            cut = np.array([thresholds[j][k] for j, k in chosen], dtype=float)
            tree = AdaptiveTree(kind[ids], arity[ids], cols[ids], weights[ids], cut,
                                self.learning_rate*values, stats, False)
            trees.append(tree)
            f += tree.predict_standardized(z)
            if valid is not None:
                vf += tree.predict_standardized(vz)
                losses.append(float(np.mean(np.logaddexp(0., vf)-vy*vf)))
                if losses[-1] < losses[best]:
                    best = t
                if t-best >= self.patience:
                    break
        return center, scale, intercept, trees, np.asarray(losses)
