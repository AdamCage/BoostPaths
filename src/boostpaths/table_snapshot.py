"""Deploy fixed adaptive ensembles with an optional global path-pruning certificate."""
from copy import deepcopy
from math import fsum
from numbers import Real

import numpy as np
from sklearn.utils.validation import check_is_fitted, validate_data

from .adaptive_paths import AdaptiveTableBase
from .adaptive_split import AdaptiveSplitBoost
from .compiled import CompiledPredictor
from .concentrated import ConcentratedTableBoost
from .direction_kernel import njit
from .geometry_kernel import _scalar
from .geometry_six import GeometryBoostSix


@njit(cache=True, fastmath=False)
def _adaptive(z, intercept, ends, offsets, kind, arity, cols, weights, cuts, values):
    out = np.empty(len(z))
    for i in range(len(z)):
        f = intercept
        start = 0
        for tree in range(len(ends)):
            cell = 0
            for j in range(start, ends[tree]):
                v = _scalar(kind[j], z[i], cols[j], weights[j], arity[j])
                cell = 2*cell+int(v > cuts[j])
            f += values[offsets[tree]+cell]
            start = ends[tree]
        out[i] = f
    return out


def _stack(path):
    blocks = [t.arrays() for t in path.estimators_]
    for k, a, cols, w, cuts, values in blocks:
        if (len(k) > 8 or k.ndim != 1 or k.shape != a.shape or k.shape != cuts.shape
                or cols.shape != (len(k), 4) or w.shape != cols.shape
                or values.shape != (1 << len(k),) or cols.dtype.kind not in "iu"
                or a.dtype.kind not in "iu" or k.dtype.kind not in "iu"
                or not np.isin(k, [1, 2, 3, 4, 5]).all()
                or not ((a >= 1) & (a <= 4)).all() or np.any((k == 3) & (a != 2))
                or np.any((k == 4) & (a != 2))
                or any(np.any((c[:n] < 0) | (c[:n] >= path.n_features_in_))
                       for c, n in zip(cols, a, strict=True))):
            raise ValueError("Invalid adaptive tree")
    ends = np.cumsum([len(b[0]) for b in blocks])
    offsets = np.cumsum([0]+[len(b[-1]) for b in blocks[:-1]])
    arrays = tuple(np.concatenate(v) for v in zip(*blocks, strict=True))
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Invalid adaptive coefficients")
    return ends, offsets, *arrays


def envelope(path):
    """A constant and a uniform radius for one fully fitted path in real arithmetic."""
    centers, radii = [float(path.intercept_)], []
    if isinstance(path, AdaptiveSplitBoost):
        tables = path.estimators_
    else:
        tables = [s.tree for s in path.steps_]
        for s in path.steps_:
            direction = s.challenger
            if direction is not None:
                if direction.kind == "linear":
                    bound = 4*fsum(abs(direction.weights))
                elif direction.kind in ("product2", "product3", "product4", "neuron", "spectral", "state"):
                    bound = 1.
                else:
                    raise ValueError("Unknown response type")
                centers.append(direction.offset)
                radii.append(abs(direction.slope)*bound)
    for tree in tables:
        lo, hi = float(tree.values.min()), float(tree.values.max())
        mid = .5*lo+.5*hi
        centers.append(mid)
        radii.append(max(mid-lo, hi-mid))
    result = fsum(centers), fsum(radii)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite envelope")
    return result


class TableSnapshot(GeometryBoostSix):
    """Self-contained fitted copy for inference and exact reference explanations.

    For budget=0, pack every path. With a positive budget, replace a maximum
    number of complete paths (keeping at least one) by their envelope centers.
    Theoretical uniform deviations are bounded by radius_ on the logit, and
    2*radius_ per grouped reference Shapley value, excluding roundoff.
    No component is removed until all smoothing operations have completed.
    """

    def __init__(self, *, budget=0.):
        self.budget = budget

    def fit(self, X, y=None):
        raise TypeError("Use TableSnapshot(...).capture(fitted_model)")

    def capture(self, model):
        if (not isinstance(self.budget, Real) or isinstance(self.budget, bool)
                or not 0 <= self.budget < np.inf):
            raise ValueError("Expected finite nonnegative logit budget")
        if not isinstance(model, (AdaptiveTableBase, ConcentratedTableBoost)):
            raise TypeError("Expected fitted adaptive or concentrated tables")
        check_is_fitted(model, "estimators_")
        paths = model.estimators_
        centers, widths = np.array([envelope(path) for path in paths]).T
        costs = np.abs(model.weights_)*widths
        drop = []
        if self.budget:
            for j in np.argsort(costs, kind="stable")[:-1]:
                if fsum(costs[drop+[j]]) > self.budget:
                    break
                drop.append(j)
        keep = np.delete(np.arange(len(paths)), drop)
        paths_copy = [deepcopy(paths[i]) for i in keep]
        packed = [_stack(p) if isinstance(p, AdaptiveSplitBoost) else CompiledPredictor(p)
                  for p in paths_copy]
        self.classes_ = model.classes_.copy()
        self.n_features_in_ = model.n_features_in_
        if hasattr(model, "feature_names_in_"):
            self.feature_names_in_ = model.feature_names_in_.copy()
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.reference_ = paths[0].center_.copy()
        self.retained_ = keep
        self.rounds_ = model.rounds_[keep].copy()
        self.radius_ = fsum(costs[drop])
        self.constant_ = fsum((model.weights_*centers)[drop])
        self.weights_ = model.weights_[keep].copy()
        self.estimators_, self._packed = paths_copy, packed
        return self

    def decision_function(self, X):
        check_is_fitted(self, "_packed")
        x = validate_data(self, X, reset=False, dtype=float, order="C")
        out = np.full(len(x), self.constant_)
        for weight, path, data in zip(self.weights_, self.estimators_, self._packed, strict=True):
            if isinstance(path, AdaptiveSplitBoost):
                raw = _adaptive(path._input(x), path.intercept_, *data)
            else:
                raw = data.decision_function(x)
            out += weight*raw
        return out

    def explain(self, X, *, reference=None, groups=None):
        check_is_fitted(self, "_packed")
        ref = self.reference_ if reference is None else reference
        base, phi = super().explain(X, reference=ref, groups=groups)
        return self.constant_+base, phi
