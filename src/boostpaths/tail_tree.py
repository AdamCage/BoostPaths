"""Trace-producing trainer for the six stateless CompactBoost trajectories.

The public estimator validates its inputs before passing arrays here. Returning
the validation logits of *every* evaluated prefix is essential for mixing.
"""
import numpy as np
from scipy.special import expit
from sklearn.utils.validation import validate_data

from .compact import CompactStep, _search
from .contrast import Tree, _encode
from .contrast_kernel import bin_columns, grow
from .compact_kernel import refit_leaves


def _initial_cuts(bins, thresholds, active):
    medians = np.zeros(len(bins))
    initial = np.zeros(len(bins), dtype=np.int64)
    for j in active:
        counts = np.bincount(bins[j], minlength=len(thresholds[j])+1)
        initial[j] = np.argmin(abs(counts.cumsum()[:-1] - bins.shape[1]/2))
        medians[j] = thresholds[j][initial[j]]
    return medians, initial


def sample_rows(rng, probability, size):
    """Systematic PPS sample. Duplicates contribute their multiplicity."""
    cdf = np.cumsum(probability)
    grid = (np.arange(size)+rng.random())*(cdf[-1]/size)
    return np.searchsorted(cdf, grid, side="right").clip(max=len(cdf)-1)


def train_path(path, x, y, validation=None, patience=50, trace_rows=None, large=False,
               importance=0.):
    """Fit an internal path on binary 0/1 labels. No validation labels enter growth."""
    path._check_params()
    if path.pool or path.extra != 1. or path.history:
        raise ValueError("Expected unpooled, stateless paths with unit leaf refit weight")
    x = validate_data(path, x, dtype=np.float64, order="C", ensure_min_samples=4)
    y = np.asarray(y, dtype=float)
    path.classes_ = np.arange(2)
    path.center_ = x.mean(axis=0)
    path.scale_ = x.std(axis=0)
    path.scale_[path.scale_ == 0] = 1.
    path.intercept_ = float(np.log((y.sum()+.5)/((1-y).sum()+.5)))
    z = _encode(x, path.center_, path.scale_)
    f = np.full(len(x), path.intercept_)
    trace = None
    if validation is not None:
        vx, vy = validation
        vz = _encode(vx, path.center_, path.scale_)
        vf = np.full(len(vx), path.intercept_)
        if trace_rows is None:
            trace_rows = slice(None)
        trace = np.empty((path.n_estimators, len(vf[trace_rows])), dtype=float)

    bins, thresholds = bin_columns(x, path.max_bins)
    sizes = np.array(list(map(len, thresholds)), dtype=np.int64)
    active = np.flatnonzero(sizes)
    medians, initial = _initial_cuts(bins, thresholds, active)
    rng, extra = map(np.random.default_rng, np.random.SeedSequence(path.random_state).spawn(2))
    n = len(y)
    m = min(n, 16384)
    split = int(.7*m)
    # The full-data correction is restricted to pure trees. On hybrid paths
    # keep the comparison and construction rows disjoint on a search round.
    full = large and n > m and not path.hybrid
    penalty = path.l2*(m/n) if full else float(path.l2)
    rows = np.arange(n) if full else None
    best, probe, gap = 0, 0, 1
    steps, losses = [], []
    for t in range(path.n_estimators):
        if full and importance > 0.:
            p = expit(f)
            magnitude = np.hypot(y-p, p*(1-p))
            prob = (1-importance)/n + importance*magnitude/max(magnitude.sum(), 1e-15)
            a = sample_rows(rng, prob, split)
            multiplier = 1/(n*prob[a])
            r = (y[a]-p[a])*multiplier
            h = np.maximum(1e-6, p[a]*(1-p[a]))*multiplier
        else:
            batch = rng.choice(n, m, replace=False)
            a, b = batch[:split], batch[split:]
            prob = expit(f[a])
            r, h = y[a]-prob, np.maximum(1e-6, prob*(1-prob))
        features = rng.permutation(active)[:max(1, int(np.ceil(.8*len(active))))]
        cols, ids, values = grow(bins, sizes, features, a, r, h, path.depth, penalty)
        cuts = np.array([thresholds[c][k] for c, k in zip(cols, ids)], dtype=float)
        searched = path.hybrid and t == probe and len(active) > 0
        if full:
            if importance == 0.:
                p = expit(f)
            values = refit_leaves(bins, cols, ids, rows, y-p, np.maximum(1e-6, p*(1-p)),
                                  rows[:0], r[:0], h[:0], path.l2*(1+(m-split)/split), 0.)
        elif not searched:
            p = expit(f[b])
            values = refit_leaves(bins, cols, ids, a, r, h, b, y[b]-p,
                                  np.maximum(1e-6, p*(1-p)), path.l2, 1.)
        tree = Tree(cols, cuts, values)
        winner, removed, share, bound = None, 0., 0., 0.
        if searched:
            gamma = path.penalty + path.drift*t/(t+15.)
            winner, removed, share, bound = _search(
                x, z, y, f, a, b, r, h, active, medians, tree, extra, path,
                gamma, bins, thresholds, sizes, initial)
            gap = 1 if winner is not None else min(2*gap, path.max_gap)
            probe += gap
        tree.values *= path.learning_rate*(1-removed)
        if winner is not None:
            winner.slope *= path.radius*share
            winner.offset *= path.radius*share
        depth_weights = np.zeros(len(cols)+1)
        depth_weights[-1] = 1.
        step = CompactStep(tree, winner, share, bound, removed, searched, depth_weights)
        steps.append(step)
        f += step.predict(x, z, f)
        if validation is not None:
            vf += step.predict(vx, vz, vf)
            losses.append(float(np.mean(np.logaddexp(0, vf)-vy*vf)))
            trace[t] = vf[trace_rows]
            if losses[-1] < losses[best]:
                best = t
            if t-best >= patience:
                break
    path.validation_loss_ = np.asarray(losses)
    path.steps_ = steps
    path.n_estimators_ = len(steps)
    return path, None if trace is None else trace[:len(steps)].copy()
