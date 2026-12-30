"""Post-fit regularization over complete original fields for TailBoost."""
import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .direction_kernel import njit
from .retention import agreement, retention, select_rows, smooth
from .tail import TailBoost


def _groups(groups, width):
    if groups is None:
        return np.arange(width, dtype=np.int64)
    g = np.asarray(groups)
    if (g.shape != (width,) or g.dtype.kind not in "iu" or g.max() >= width
            or not np.array_equal(np.unique(g), np.arange(int(g.max())+1))):
        raise ValueError("Expected consecutive integer groups from zero, one per column")
    return g.astype(np.int64, copy=True)


@njit(cache=True)
def _apply_groups(values, columns, cuts, reference, groups, keep):
    """Integrate bit masks of all columns belonging to the same player jointly."""
    out = values.copy()
    visited = 0
    freq = np.zeros(len(out), dtype=np.int64)
    for i in range(len(columns)):
        if visited & (1 << i):
            continue
        player = groups[columns[i]]
        q = keep[player]
        if q == 1.:
            continue
        mask = 0
        for bit in range(i, len(columns)):
            if groups[columns[bit]] == player:
                mask |= 1 << bit
        visited |= mask
        freq[:] = 0
        for row in reference:
            key = 0
            for bit in range(i, len(columns)):
                if mask & (1 << bit) and row[columns[bit]] > cuts[bit]:
                    key |= 1 << bit
            freq[key] += 1
        for base in range(len(out)):
            if base & mask:
                continue
            total = 0.
            sub = mask
            while True:
                total += freq[sub] * out[base | sub]
                if sub == 0:
                    break
                sub = (sub-1) & mask
            avg = total / len(reference)
            sub = mask
            while True:
                key = base | sub
                out[key] += (1-q)*(avg-out[key])
                if sub == 0:
                    break
                sub = (sub-1) & mask
    return out


def _keep(keep, groups):
    keep = np.asarray(keep, dtype=float)
    if keep.shape != (int(groups.max())+1,) or not np.all((0 <= keep) & (keep <= 1)):
        raise ValueError("Expected one probability per group")
    return keep


def grouped_table(values, columns, cuts, reference, groups, keep):
    """Average over independent empirical draws of entire fields of one tree."""
    reference = np.asarray(reference, dtype=float)
    columns, cuts = np.asarray(columns), np.asarray(cuts, dtype=float)
    values = np.asarray(values, dtype=float)
    if (reference.ndim != 2 or not reference.size or not np.isfinite(reference).all()
            or columns.ndim != 1 or cuts.shape != columns.shape
            or (columns.size and columns.dtype.kind not in "iu")
            or np.any(columns < 0) or np.any(columns >= reference.shape[1])
            or values.shape != (1 << len(columns),)):
        raise ValueError("Invalid tree or reference data")
    groups = _groups(groups, reference.shape[1])
    return _apply_groups(values, columns.astype(np.int64), cuts, reference, groups, _keep(keep, groups))


def group_agreement(paths, rows, groups):
    """Estimate common attribution energy from grouped games with observed anchors."""
    groups = _groups(groups, rows.shape[1])
    count = groups.max()+1
    if np.array_equal(groups, np.arange(rows.shape[1])):
        return agreement(paths, rows)
    terms = []
    for path in paths:
        if count == rows.shape[1]:
            refs = [path.center_]
        else:
            refs = rows[:4]
        values = np.mean([path.explain(rows, reference=r, groups=groups)[1] for r in refs], axis=0)
        values -= values.mean(axis=0)
        norm = np.sqrt(np.mean(np.sum(values**2, axis=1)))
        if norm > 1e-12:
            terms.append(values/norm)
    if not terms:
        return np.ones(count), np.zeros(count)
    stack = np.stack(terms)
    signal = np.mean(stack.mean(axis=0)**2, axis=0)
    total = np.mean(stack**2, axis=(0, 1))
    score = np.divide(signal, total, out=np.ones_like(signal), where=total > 1e-16)
    return np.clip(score, 0., 1.), signal


def smooth_groups(paths, rows, groups, keep):
    """Change tree values in place and preserve each path's mean on the given rows."""
    rows = np.asarray(rows, dtype=np.float64)
    if (rows.ndim != 2 or not rows.size or not np.isfinite(rows).all()
            or any(p.n_features_in_ != rows.shape[1] for p in paths)):
        raise ValueError("Expected finite reference rows of the fitted width")
    groups = _groups(groups, rows.shape[1])
    keep = _keep(keep, groups)
    if len(keep) == rows.shape[1]:
        return smooth(paths, rows, keep[groups])
    for path in paths:
        delta = 0.
        for step in path.steps_:
            tree = step.tree
            old = tree.predict(rows)
            tree.values = _apply_groups(tree.values, tree.columns, tree.cuts, rows, groups, keep)
            delta += float((old-tree.predict(rows)).mean())
        path.intercept_ += delta


class GroupTailBoost(TailBoost):
    """TailBoost with joint replacement of columns representing one field.

    Supply contiguous, zero-based field IDs in fit(..., groups=...). Fitted
    groups_ maps columns to fields, retention_ has one value per field.
    Pass groups=model.groups_ to explain for field-level attributions.
    With the default singleton groups, training matches TailBoost.
    """

    def fit(self, X, y, *, validation_indices=None, groups=None):
        """Learn the same paths and prefix law, then apply field-level smoothing."""
        self._check()
        if self.temperature < 1e-10:
            raise ValueError("Temperature too small for the floating-point solver")
        x, y = validate_data(self, X, y, dtype=np.float64, order="C", ensure_min_samples=6)
        check_classification_targets(y)
        classes, target = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Only binary classification is supported. Expected exactly two classes.")
        groups = _groups(groups, x.shape[1])
        train, val = self._split(target, validation_indices)
        params = dict(self.get_params(), disagreement=0., shrink=0.)
        raw = TailBoost(**params).fit(x, y, validation_indices=val)
        strength = self.shrink
        if self.large and len(train) > 16384:
            if self.large_shrink == "decay":
                strength *= (16384/len(x))**2
            elif self.large_shrink == "off":
                strength = 0.
        keep = np.ones(groups.max()+1)
        if self.disagreement or strength:
            rows = select_rows(x)
            score, signal = group_agreement(raw.estimators_, rows, groups)
            keep = retention(score, signal, self.disagreement, strength)
            smooth_groups(raw.estimators_, rows, groups, keep)
        for key in ("estimators_", "classes_", "validation_curves_", "tail_weights_",
                    "rounds_", "weights_", "gap_", "n_iter_"):
            setattr(self, key, getattr(raw, key))
        self.groups_, self.retention_ = groups, keep
        return self
