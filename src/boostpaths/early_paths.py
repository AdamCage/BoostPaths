"""045. Label-free path features of a frozen LightGBM scoring model."""
from numbers import Integral

import lightgbm as lgb
import numpy as np


BASE_NAMES = ("first_single", "first_leaves", "trees",
              "leaf_min", "leaf_mean", "leaf_inv", "leaf_missing",
              "net", "length", "energy", "A", "relative", "positive", "max_abs",
              "Cpi", "Cpi_zero")
_EPS = 1e-12
_DRAWS = 8


def _leaves(tree):
    """Return each leaf's raw contribution and in-bag count in leaf ID order."""
    values = np.full(tree["num_leaves"], np.nan)
    counts = np.zeros(len(values), dtype=np.int64)
    stack = [tree["tree_structure"]]
    while stack:
        node = stack.pop()
        if "split_index" in node:
            stack.extend((node["left_child"], node["right_child"]))
        else:
            # A tree without splits can omit leaf_index. Older dumps can
            # omit leaf_count or record zero when the count is unavailable.
            i = 0 if len(values) == 1 else node["leaf_index"]
            values[i] = node["leaf_value"]
            counts[i] = node.get("leaf_count") or 0
    if not np.isfinite(values).all():
        raise ValueError("Invalid LightGBM leaf values")
    return values, counts


def _support(counts):
    """Summarize known counts only, flagging the fraction unavailable."""
    counts = np.sort(counts, axis=1)
    known = counts > 0
    n = known.sum(axis=1)
    divisor = np.maximum(1, n)
    smallest = counts.min(axis=1, where=known, initial=np.iinfo(counts.dtype).max)
    mean = np.where(known, counts, 0).sum(axis=1) / divisor
    inverse = (known / (1. + np.maximum(counts, 0))).sum(axis=1) / divisor
    m = counts.shape[1]
    return np.where(n, smallest, 0), mean, inverse, (m - n) / max(m, 1)


def _shape(v, seed):
    """Use a canonical order for all controls, including the shared denominator."""
    v = np.ascontiguousarray(v, dtype=float)
    m = v.shape[1]
    sorted_v = np.sort(v, axis=1)
    net = sorted_v.sum(axis=1)
    length = np.abs(sorted_v).sum(axis=1)
    energy = np.square(sorted_v).sum(axis=1)
    cancellation = 2 * np.minimum(np.maximum(sorted_v, 0).sum(axis=1),
                                  np.maximum(-sorted_v, 0).sum(axis=1))
    relative = np.divide(cancellation, length, out=np.zeros_like(length), where=length > 0)
    positive = (sorted_v > 0).sum(axis=1) / max(m, 1)
    largest = np.abs(sorted_v).max(axis=1, initial=0.)
    # Center before squaring to avoid cancellation when the steps nearly agree.
    cpi = 2 * np.square(sorted_v - net[:, None] / max(m, 1)).sum(axis=1)
    small = cpi <= _EPS
    controls = net, length, energy, cancellation, relative, positive, largest, cpi, small

    def ratio(steps):
        curvature = np.square(np.diff(steps, axis=1)).sum(axis=1)
        return np.divide(curvature, cpi, out=np.ones_like(cpi), where=~small) - 1.

    order = ratio(v)[:, None]
    shuffled = np.zeros((len(v), _DRAWS))
    rng = np.random.default_rng(seed)
    half = m // 2
    for j in range(_DRAWS):
        columns = np.concatenate((rng.permutation(half), half + rng.permutation(m - half)))
        shuffled[:, j] = ratio(np.take(v, columns, axis=1))
    return controls, order, shuffled


def describe(model: lgb.Booster, X: np.ndarray, ntrees: int, seed: int
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return base, observed order and eight within-half controls for each X.

    Pass the same seed for every cohort and batch scored by this model.
    Only the first three base columns use the first tree. All other features
    describe the suffix of the selected prefix, starting with tree two.
    """
    if (not isinstance(ntrees, Integral) or isinstance(ntrees, bool) or ntrees < 1
            or not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0):
        raise ValueError("Expected a positive tree count and a nonnegative seed")
    if X.ndim != 2 or not X.size or X.shape[1] != model.num_feature():
        raise ValueError("Expected a nonempty matrix in model feature order")
    dump = model.dump_model(num_iteration=int(ntrees))
    trees = dump["tree_info"]
    if dump["num_tree_per_iteration"] != 1 or not trees:
        raise ValueError("Expected a fitted single-output LightGBM model")
    n, t = len(X), len(trees)
    ids = model.predict(X, pred_leaf=True, num_iteration=t, num_threads=1).reshape(n, t)
    steps = np.empty((n, t))
    counts = np.empty((n, t - 1), dtype=np.int64)
    for j, tree in enumerate(trees):
        values, support = _leaves(tree)
        steps[:, j] = values[ids[:, j]]
        if j:
            counts[:, j - 1] = support[ids[:, j]]
    raw = model.predict(X, raw_score=True, num_iteration=t, num_threads=1)
    if not np.allclose(steps.sum(axis=1), raw, rtol=0., atol=1e-10):
        raise ValueError("LightGBM contributions do not reproduce the selected raw score")
    first = trees[0]["num_leaves"]
    metadata = np.broadcast_to([int(first == 1), first, t], (n, 3))
    controls, order, shuffled = _shape(steps[:, 1:], seed)
    base = np.column_stack((metadata, *_support(counts), *controls))
    return base, order, shuffled
