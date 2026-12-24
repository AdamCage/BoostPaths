"""Unsupervised diagnostics for one classifier, evaluated on held-out objects."""

import numpy as np
from catboost import CatBoostClassifier
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import expit

from .paths import extract_path


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den != 0)


def _score(final: np.ndarray) -> np.ndarray:
    absolute = np.abs(final)
    entropy = np.logaddexp(0, -absolute) + absolute * expit(-absolute)
    return np.column_stack((final, absolute, expit(final), entropy))


def _bag(increments: np.ndarray) -> np.ndarray:
    # Canonical summation order avoids leaking the permutation via roundoff.
    v = np.sort(np.ascontiguousarray(increments), axis=1)
    magnitude = np.abs(v)
    total = magnitude.sum(axis=1)
    cancellation = 2 * np.minimum(
        np.maximum(v, 0).sum(axis=1), np.maximum(-v, 0).sum(axis=1)
    )
    return np.column_stack((
        total, cancellation, v.std(axis=1), (v > 0).mean(axis=1),
        (v == 0).mean(axis=1), np.quantile(magnitude, .9, axis=1),
        _ratio(magnitude.max(axis=1), total),
        _ratio((v * v).sum(axis=1), total**2),
    ))


def _ordered(v: np.ndarray, bias: float, final: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.ascontiguousarray(v)
    t = v.shape[1]
    raw = bias + v.cumsum(axis=1)
    raw[:, -1] = final  # same endpoint for both orders, even at machine precision
    late = slice(3 * t // 4, t)
    tail = np.column_stack((
        raw[:, late].std(axis=1),
        np.abs(raw[:, late] - final[:, None]).mean(axis=1),
        np.abs(v[:, late]).sum(axis=1), v[:, late].sum(axis=1),
    ))
    time = np.arange(1, t + 1) / t
    residual = raw - (bias + (final - bias)[:, None] * time)
    disagree = (raw > 0) != (final > 0)[:, None]
    positions = np.ceil(t * np.array([.1, .25, .5, .75])).astype(int) - 1
    magnitude = np.abs(v)
    order = np.column_stack((
        tail, residual[:, positions], residual.mean(axis=1),
        np.abs(residual).max(axis=1),
        (disagree[:, 1:] != disagree[:, :-1]).sum(axis=1),
        (time * disagree).max(axis=1),
        (v[:, 1:] * v[:, :-1] < 0).sum(axis=1),
        _ratio((time * magnitude).sum(axis=1), magnitude.sum(axis=1)),
    ))
    return tail, order


def _leaves(train: np.ndarray, query: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Empirical leaf counts on full train and similarities to a fixed subsample."""
    sizes = np.asarray(counts, dtype=np.int64)
    offsets = sizes.cumsum() - sizes
    occupancy = np.bincount((train + offsets).ravel(), minlength=int(sizes.sum()))
    support = occupancy[query + offsets]
    # One shared, deterministic reference, independent of the order control.
    if len(train) > 512:
        rows = np.random.default_rng(0).choice(len(train), size=512, replace=False)
        train = train[rows]
    k = min(5, len(train))
    nearest = np.empty((len(query), k))
    for start in range(0, len(query), 256):
        batch = slice(start, start + 256)
        dist = cdist(query[batch], train, metric="hamming")
        nearest[batch] = 1 - np.partition(dist, k - 1, axis=1)[:, :k]
    return np.column_stack((
        support.min(axis=1), np.quantile(support, .1, axis=1),
        np.median(support, axis=1), (1 / (1 + support)).mean(axis=1),
        (support == 0).mean(axis=1), nearest.max(axis=1), nearest.mean(axis=1),
    ))


def _distance(train: np.ndarray, query: np.ndarray) -> np.ndarray:
    mean, std = train.mean(axis=0), train.std(axis=0)
    std[std == 0] = 1
    k = min(5, len(train))
    tree = cKDTree((train - mean) / std)
    d, _ = tree.query((query - mean) / std, k=list(range(1, k + 1)), workers=1)
    return np.column_stack((d[:, 0], d.mean(axis=1)))


def build_features(model: CatBoostClassifier, X_train, X, *, seed: int) -> dict[str, np.ndarray]:
    """Compute separate blocks, without targets or refitting on query data.

    The caller supplies train and disjoint query rows in model feature order.
    Both matrices must contain only finite numbers. The seed affects shuffle only.
    """
    train, query = np.asarray(X_train, dtype=float), np.asarray(X, dtype=float)
    if (train.ndim != 2 or query.ndim != 2 or train.shape[1] != query.shape[1]
            or not train.size or not query.size or not np.isfinite(train).all()
            or not np.isfinite(query).all()):
        raise ValueError("Expected finite non-empty numeric train and query matrices")
    path = extract_path(model, query)
    train_leaf = model.calc_leaf_indexes(train, thread_count=1)
    final = path.raw[:, -1]
    perm = np.random.default_rng(seed).permutation(path.increments.shape[1])
    tail, order = _ordered(path.increments, path.bias, final)
    _, shuffle = _ordered(path.increments[:, perm], path.bias, final)
    return {
        "score": _score(final),
        "tail": tail,
        "bag": _bag(path.increments),
        "order": order,
        "shuffle": shuffle,
        "leaves": _leaves(train_leaf, path.leaf, model.get_tree_leaf_counts()),
        "distance": _distance(train, query),
    }
