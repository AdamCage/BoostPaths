"""Deterministic membership certificates for top-k absolute grouped logit Shapley values."""
from itertools import combinations
from math import fsum
from numbers import Integral

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .adaptive_split import AdaptiveSplitBoost
from .table_snapshot import TableSnapshot


def sum_norm(d):
    """Sharp l-infinity game to scalar norm of phi_i + phi_j for distinct players."""
    if not isinstance(d, Integral) or d < 2:
        raise ValueError("A pair requires at least two players")
    return 3.-1./(d if d % 2 else d-1)


def _atoms(path):
    if isinstance(path, AdaptiveSplitBoost):
        for tree in path.estimators_:
            cols = [int(j) for c, a in zip(tree.columns, tree.arity, strict=True) for j in c[:a]]
            yield cols, .5*(float(tree.values.max())-float(tree.values.min()))
        return
    for step in path.steps_:
        tree, alt = step.tree, step.challenger
        yield tree.columns, .5*(float(tree.values.max())-float(tree.values.min()))
        if alt is not None:
            if alt.state != 0.:
                raise ValueError("Path must be additive, without a recurrent state")
            span = 4*fsum(abs(alt.weights)) if alt.kind == "linear" else 1.
            yield alt.columns, abs(alt.slope)*span


def _bounds(model, keep, groups):
    d = int(groups.max())+1
    field = np.zeros(d)
    common = {}
    for idx, (p, w) in enumerate(zip(model.estimators_, model.weights_, strict=True)):
        if idx in keep or w == 0.:
            continue
        for columns, width in _atoms(p):
            radius = width*abs(w)
            if radius == 0.:
                continue
            support = sorted({int(groups[c]) for c in columns})
            for i in support:
                field[i] += 2*radius
            for key in combinations(support, 2):
                info = common.setdefault(key, np.zeros(2))
                info[0] += 2*radius
                info[1] += (4-sum_norm(len(support)))*radius
    if not np.isfinite(field).all():
        raise ValueError("Invalid field bounds")
    return field, common


def _test(terms, k, field, common, slack):
    """Check all signed inequalities across the membership boundary."""
    x = np.asarray(terms, dtype=float)
    if (x.ndim != 2 or x.shape[1] != len(field) or not np.isfinite(x).all()
            or isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k < len(field)
            or not 0 <= slack < np.inf):
        raise ValueError("Need finite contributions and 1 <= k < field count")
    ids = np.argsort(-np.abs(x), axis=1, kind="stable")
    margin = np.full(len(x), np.inf)
    for r, order in enumerate(ids):
        for i in order[:k]:
            sign = 1. if x[r, i] >= 0 else -1.
            for j in order[k:]:
                pair = (min(i, j), max(i, j))
                both = common.get(pair, (0., 0.))
                bound = field[i]+field[j]
                same = max(0., bound-both[0])
                opposite = max(0., bound-both[1])
                margin[r] = min(margin[r], abs(x[r, i])-sign*x[r, j]-same,
                                abs(x[r, i])+sign*x[r, j]-opposite)
    return ids[:, :k], margin > slack, margin


class RankedTableSnapshot(TableSnapshot):
    """A compressed snapshot with support-sensitive certificates on the original model.

    The reference and groups must be the same in both games. A True result is
    sufficient for the unordered top-k set, not the order within the set. The
    bounds refer to real arithmetic. The optional slack is a numerical guard,
    not a formal floating-point proof.
    """

    def capture(self, model, *, groups=None):
        check_is_fitted(model, "estimators_")
        p = model.n_features_in_
        g = np.arange(p) if groups is None else np.asarray(groups)
        if (g.shape != (p,) or g.dtype.kind not in "iu"
                or not np.array_equal(np.unique(g), np.arange(len(np.unique(g))))):
            raise ValueError("Expected contiguous integer group numbers from zero")
        super().capture(model)
        self.groups_ = g.astype(np.int64)
        self.field_bounds_, self._common = _bounds(model, set(self.retained_), self.groups_)
        return self

    def top_set(self, X, *, k=3, reference=None, slack=1e-10):
        """Return the snapshot baseline, grouped values, top-k IDs, coverage flag and margin."""
        check_is_fitted(self, "field_bounds_")
        base, phi = self.explain(X, reference=reference, groups=self.groups_)
        return base, phi, *_test(phi, k, self.field_bounds_, self._common, slack)
