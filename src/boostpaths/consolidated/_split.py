"""Validation roles, group connectivity and exact frequency weights."""
from __future__ import annotations

import numpy as np

from ._schema import Schema, _float, _key


def _vector(x, n, name):
    if name in ("y","groups","eval_groups") and isinstance(x,(list,tuple)):
        v = np.asarray(x,dtype=object)
    else:
        v = np.asarray(x)
    if v.ndim != 1 or len(v) != n:
        raise ValueError(f"{name} must be a vector of length {n}")
    return v


def _stack(left, right):
    # Validation must not change the type, spelling or numerical precision of train keys.
    if left.dtype != right.dtype:
        return np.concatenate((left, right), dtype=object)
    return np.concatenate((left, right))


def _weights(w, n):
    if w is None:
        return np.ones(n, dtype=np.int64)
    w = _float(_vector(w, n, "sample_weight"))
    if not np.isfinite(w).all() or w.min() < 0 or w.max() == 0:
        raise ValueError("Weights must be finite, nonnegative and have positive total mass")
    return w


def _frequency_counts(w):
    # Apply one common scale, including for procedures which refit on train and stop.
    for scale in range(1, 101):
        z = w * scale
        if z.max() > 64:
            break
        if np.all(np.abs(z - np.rint(z)) < 1e-12) and np.all((z == 0) | (z >= 1)):
            return np.rint(z).astype(np.int64)
    raise ValueError("Use frequency weights representable with at most 64 copies per row "
                     "and a common integer multiplier up to 100")


def _profiles(a, cats):
    if not cats:
        x = _float(a)
    else:
        x = np.empty(a.shape, dtype=np.float64)
        for j in range(a.shape[1]):
            if j in cats:
                d = {}
                x[:, j] = [d.setdefault(_key(v), len(d)) for v in a[:, j]]
            else:
                x[:, j] = _float(a[:, j])
    x[x == 0] = 0
    x[np.isnan(x)] = np.nan
    bits = x.view(f"V{x.strides[0]}").ravel()
    return np.unique(bits, return_inverse=True)[1].ravel()


def _blocks(profiles, supplied):
    if supplied is None:
        return profiles
    g = _vector(supplied, len(profiles), "groups")
    if g.dtype.kind not in "iu":
        keys = [_key(k) for k in g]
        if None in keys:
            raise ValueError("Groups may not be missing")
        ids = {k: i for i, k in enumerate(sorted(set(keys)))}
        g = np.array([ids[k] for k in keys])
    # Join whole groups if identical rows would cross a boundary.
    parent = {}
    seen = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for p, k in zip(profiles, g, strict=True):
        parent.setdefault(k, k)
        u, v = find(k), find(seen.setdefault(p, k))
        parent[max(u, v)] = min(u, v)
    return np.array([find(k) for k in g])


def _auto(y, g, seed):
    levels = np.unique(g)
    if len(levels) < 5:
        raise ValueError("Automatic validation requires at least five distinct groups or profiles")
    rng = np.random.default_rng(seed)
    n = max(2, (len(levels)+2)//5)
    # Balancing is by labels and group sizes only. No fitted model enters the split.
    best = None
    for _ in range(32):
        valid = np.isin(g, rng.permutation(levels)[:n])
        if not np.ptp(y[~valid]):
            continue
        cost = abs(valid.mean()-.2) + abs(y[valid].mean()-y.mean()) + int(not np.ptp(y[valid]))
        if best is None or cost < best[0]:
            best = cost, valid
    if best is None:
        raise ValueError("No validation split leaves two training classes. Supply eval_set")
    return best[1]


def validation_halves(groups, time, seed):
    if time is not None:
        levels = np.unique(time)
        if len(levels) < 2:
            raise ValueError("Provide two successive validation periods for stopping and calibration")
        cal = time >= levels[len(levels)//2]
    else:
        levels, group = np.unique(groups, return_inverse=True)
        if len(levels) < 2:
            raise ValueError("Validation requires at least two groups")
        order = np.random.default_rng([seed, 260, 0]).permutation(len(levels))
        cal = (order[group.ravel()] % 2).astype(bool)
    if np.intersect1d(groups[cal], groups[~cal]).size:
        raise ValueError("A group or identical profile crosses the validation time boundary")
    return ~cal, cal


def _times(time, n):
    t = _vector(time, n, "time")
    if t.dtype.kind not in "iufM" or not np.isfinite(t).all():
        raise ValueError("Use finite numeric times or numpy datetime64 values")
    return t


def _labels(y, n):
    y = _vector(y, n, "y")
    if y.dtype.kind not in "iufbUSO" or any(_key(k) is None for k in y):
        raise ValueError("Class labels must be finite numbers or strings")
    if len({isinstance(k,str) for k in y})>1:
        raise ValueError("Use either numbers or strings for all class labels")
    return y


def prepare(X, y, seed, *, cat_features=None, sample_weight=None, groups=None,
            eval_set=None, eval_groups=None, eval_sample_weight=None, time=None, eval_time=None):
    if (time is None) != (eval_time is None) or (time is not None and eval_set is None):
        raise ValueError("Time-ordered fitting needs eval_set, time and eval_time")
    schema = Schema.describe(X, cat_features)
    a = schema.extract(X)
    n = len(a)
    y = _labels(y, n)
    w = _weights(sample_weight, n)
    if schema.names is None and cat_features is None and a.dtype.kind=="O" and (w==0).any():
        schema = Schema.describe(a[w>0], None)
    classes = np.unique(y[w > 0])
    if len(classes) != 2:
        raise ValueError("Training requires exactly two classes with positive weight")
    if groups is not None:
        groups = _vector(groups, n, "groups")
    ordered = None
    if eval_set is not None:
        if not isinstance(eval_set, (tuple, list)) or len(eval_set) != 2:
            raise ValueError("eval_set must be a single (X_valid, y_valid) pair")
        b = schema.extract(eval_set[0])
        m = len(b)
        z = _labels(eval_set[1], m)
        if not np.isin(z, classes).all():
            raise ValueError("Unknown labels in eval_set")
        if (groups is None) != (eval_groups is None):
            raise ValueError("Specify both groups and eval_groups")
        if groups is not None:
            groups = _stack(groups, _vector(eval_groups, m, "eval_groups"))
        if time is not None:
            left, right = _times(time, n), _times(eval_time, m)
            if (left.dtype.kind == "M") != (right.dtype.kind == "M") or max(left) >= min(right):
                raise ValueError("Training must strictly precede validation in time")
            ordered = np.concatenate((left, right))
        w = np.concatenate((w, _weights(eval_sample_weight, m)))
        a = _stack(a, b)
        y = _stack(y, z)
    elif eval_groups is not None or eval_sample_weight is not None:
        raise ValueError("eval_groups and eval_sample_weight require eval_set")

    w = _frequency_counts(w)
    keep = np.flatnonzero(w)
    w, y, a = w[keep], (y[keep] == classes[1]).astype(np.int64), a[keep]
    g = _blocks(_profiles(a, schema.cats), None if groups is None else groups[keep])
    valid = _auto(y, g, seed) if eval_set is None else keep >= n
    if np.intersect1d(g[valid], g[~valid]).size:
        raise ValueError("Group or identical profile shared between training and validation")
    i = np.repeat(np.flatnonzero(~valid), w[~valid])
    j = np.repeat(np.flatnonzero(valid), w[valid])
    if len(np.unique(g[i])) < 3 or len(np.unique(g[j])) < 2:
        raise ValueError("Need at least three training and two validation groups")
    t = None if ordered is None else ordered[keep[j]]
    stop, cal = validation_halves(g[j], t, seed)
    schema.fit(a[i])
    return (schema, classes, dict(x=schema.encode(a[i]), y=y[i], g=g[i]),
            dict(x=schema.encode(a[j]), y=y[j], g=g[j], time=t, stop=stop, cal=cal))
