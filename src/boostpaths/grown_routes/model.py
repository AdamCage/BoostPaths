"""Six-path routing with a different threshold search on the two screened paths."""
from numbers import Integral

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from ..aligned_routes import AlignedRouteBoost
from ..compact_six import CompactBoostSix
from ..consensus_fork import _fields
from ..contrast_kernel import bin_columns
from ..fork_table import coordinates
from ..ladder_fork import settings
from ..partition_table import _encode
from ..pathcontrast import path_weights
from ..ranked_routes import make, trajectory
from ..ratio_boost import RatioBoost
from ..regularized_subtree import stabilize
from ..route_profiles import SHARED
from .search import align_step


_BINARY_ONLY = "Only binary classification is supported. Expected exactly two classes."


def _screened(grid, sizes, coords, y, seed, length, params, model, valid, rule, mode):
    """Keep the original column and row streams independent of the alignment search."""
    bias = float(np.log((y.sum() + .5) / ((1. - y).sum() + .5)))
    f = np.full(len(y), bias)
    if valid is not None:
        z, target = valid
        vf = np.full(len(target), bias)
    active = np.flatnonzero(sizes > 1)
    width = min(24, max(min(6, len(active)), int(np.ceil(.85 * len(active)))))
    rng = np.random.default_rng(seed)
    draw = np.random.default_rng([seed, 189])
    rows = np.arange(len(y))
    size = min(model.sample, len(y) // 2)
    losses, trees, best = [], [], 0
    stats = np.zeros(4)
    for t in range(length):
        p = expit(f)
        g, h = y - p, np.maximum(p * (1. - p), 1.e-6)
        cols = rng.permutation(active)[:width]
        idx = draw.permutation(len(y))[:2 * size]
        a, b = idx[:size], idx[size:]
        fraction = rule.fraction if t % rule.period == 0 else 0.
        adapted = align_step(grid, sizes, coords, cols, a, g, h, params[1], mode) if fraction else coords
        table, ids, part = make(grid, sizes, adapted, f, y, g, h, cols, a, b, rows,
                                [seed, t, 165], params, model, fraction)
        stats += part
        f += table.values[ids]
        if valid is None:
            trees.append(table)
        else:
            vf += table.predict(z, sizes)
            losses.append(np.mean(np.logaddexp(0., vf) - target * vf))
            if losses[-1] < losses[best]:
                best = t
            if t - best >= model.patience:
                break
    return bias, trees, np.asarray(losses), stats


def _paths(estimator, x, y, lengths, validation=None):
    """Learn a fresh bin grid for each of the selection and refit stages."""
    grid, cuts = bin_columns(x, estimator.max_bins)
    sizes = np.array([len(c) + 1 for c in cuts])
    coords = coordinates(sizes)
    valid = None
    if validation is not None:
        z, target = validation
        valid = _encode(z, cuts), target
    result = []
    for i, (params, n, rule) in enumerate(zip(settings("ladder"), lengths, SHARED, strict=True)):
        opt = RatioBoost(strategy=rule.strategy, prior=rule.prior, scale=rule.scale, second=rule.second)
        args = grid, sizes, coords, y, estimator.random_state + i, int(n), params, opt, valid
        if rule.fraction:
            bias, trees, curve, stats = _screened(*args, rule, estimator.alignment)
        else:
            bias, trees, curve, stats = trajectory(*args, fraction=0., period=rule.period)
        if valid is not None:
            result.append(curve)
        else:
            count = sum(tree.coords is not coords for tree in trees)
            result.append(((bias, cuts, sizes, trees), stats, count))
    return result


class GrowingRouteBoost(AlignedRouteBoost):
    """Logistic routing ensemble with a choice of threshold alignment.

    The 'grow' mode extends promising products of threshold signs on two
    screened paths. 'hybrid' also considers the original coarse proposals.
    The 'off', 'coarse' and 'refine' controls delegate to AlignedRouteBoost.
    n_estimators limits the number of validation iterations per path.
    Use CompiledAligned for a numeric snapshot after fitting.
    """

    def __init__(self, *, n_estimators=768, random_state=0, alignment="grow"):
        super().__init__(n_estimators=n_estimators, random_state=random_state, alignment=alignment)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X, y, *, validation_indices=None, groups=None):
        """Select path lengths on the holdout, then refit all paths on all supplied rows.

        validation_indices contains distinct zero-based row indices into X.
        groups maps columns to consecutive field IDs starting at zero. Pass
        groups again to explain when attributing to whole fields.
        """
        if self.alignment not in ("grow", "hybrid"):
            try:
                return super().fit(X, y, validation_indices=validation_indices, groups=groups)
            except ValueError as exc:
                # The older estimator predates the sklearn binary-only diagnostic.
                if str(exc) == "Expected binary labels":
                    raise ValueError(_BINARY_ONLY) from exc
                raise
        for name in ("n_estimators", "random_state"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < int(name == "n_estimators"):
                raise ValueError("Invalid " + name)
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, y = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError(_BINARY_ONLY)
        groups = _fields(groups, x.shape[1])
        tr, va = CompactBoostSix(random_state=self.random_state)._split(y, validation_indices)
        curves = _paths(self, x[tr], y[tr], [self.n_estimators] * len(SHARED), (x[va], y[va]))
        rounds, _ = path_weights(curves, len(va))
        fits = _paths(self, x, y, rounds)
        self.estimators_ = [item[0] for item in fits]
        self.pruning_stats_ = np.stack([item[1] for item in fits])
        self.aligned_counts_ = np.array([item[2] for item in fits])
        self.rules_ = SHARED
        self.classes_, self.center_ = classes, x.mean(axis=0)
        self.rounds_, self.validation_curves_ = rounds, curves
        self.validation_loss_ = np.array([c[n - 1] for c, n in zip(curves, rounds, strict=True)])
        return stabilize(self, x, len(va), groups, self.allowance, self.threshold)
