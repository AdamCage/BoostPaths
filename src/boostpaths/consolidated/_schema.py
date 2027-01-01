"""Input schema shared by training, validation and inference."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
import numpy as np


def _frame(x):
    return hasattr(x, "columns") and hasattr(x, "to_numpy")


def _names(x):
    if not _frame(x):
        return None
    cols = tuple(x.columns)
    if len(set(cols)) != len(cols) or not all(isinstance(k, (str, Integral)) for k in cols):
        raise ValueError("Column names must be distinct strings or integers")
    return cols


def _matrix(x):
    if _frame(x):
        a = x.to_numpy(na_value=np.nan)
    elif isinstance(x, np.ndarray):
        a = x
    else:
        a = np.asarray(x, dtype=object)
    if a.ndim != 2 or not a.shape[1] or not a.shape[0] or np.iscomplexobj(a):
        raise ValueError("X must be a non-empty 2-D table of real-valued or categorical columns")
    return a


def _categories(x, a, names, requested):
    if requested is None:
        if _frame(x):
            return tuple(i for i, d in enumerate(x.dtypes) if d.kind in "bOUS")
        if a.dtype.kind == "O":
            return tuple(i for i in range(a.shape[1]) if any(
                isinstance(t, (str, bool, np.bool_)) for t in a[:, i]))
        return tuple(range(a.shape[1])) if a.dtype.kind in "bUS" else ()
    if isinstance(requested, str):
        raise TypeError("Pass cat_features as a sequence of names or indices")
    result = []
    for value in requested:
        if isinstance(value, str) and names and value in names:
            value = names.index(value)
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                or not 0 <= value < a.shape[1] or value in result):
            raise ValueError(f"Unknown, invalid or repeated categorical field {value!r}")
        result.append(int(value))
    return tuple(sorted(result))


def _key(value):
    # Keep numeric IDs ordered as numbers. '1' is distinct from 1.
    if value is None:
        return None
    if isinstance(value, str):
        return (1, str(value))
    if isinstance(value, (Real, np.bool_)):
        if value != value:
            return None
        if not np.isfinite(value):
            raise ValueError("Infinite category")
        return (0, value.item() if isinstance(value, np.generic) else value)
    raise ValueError("Categories must be numbers, strings or missing")


def _float(a):
    try:
        x = np.array(a, dtype=float, order="C", copy=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Non-numeric input. Specify categorical columns in cat_features") from exc
    if np.isinf(x).any():
        raise ValueError("Infinite values are not supported")
    return x


@dataclass
class Schema:
    width: int
    names: tuple | None
    cats: tuple[int, ...]
    maps: dict
    fill: np.ndarray

    @classmethod
    def describe(cls, x, cat_features):
        names = _names(x)
        a = _matrix(x)
        return cls(a.shape[1], names, _categories(x, a, names, cat_features), {}, np.zeros(a.shape[1]))

    def extract(self, x):
        if _names(x) != self.names:
            raise ValueError("Column names or order do not match training")
        a = _matrix(x)
        if a.shape[1] != self.width:
            raise ValueError("Unexpected number of columns")
        return a

    def fit(self, a):
        self.maps = {}
        for j in range(self.width):
            col = a[:, j]
            if j in self.cats:
                if col.dtype.kind in "biuf":
                    keys, counts = np.unique(col[~np.isnan(col)], return_counts=True)
                    if np.isinf(keys).any():
                        raise ValueError("Infinite category")
                    ranks = np.empty(len(keys), dtype=np.int64)
                    ranks[np.argsort(-counts, kind="stable")] = 1 + np.arange(len(keys))
                    self.maps[j] = (keys, np.r_[ranks, 0])
                else:
                    counts = {}
                    for value in col:
                        k = _key(value)
                        if k is not None:
                            counts[k] = counts.get(k, 0) + 1
                    order = sorted(counts, key=lambda k: (-counts[k], k))
                    self.maps[j] = {k: i+1 for i, k in enumerate(order)}
            else:
                col = _float(col)
                finite = col[~np.isnan(col)]
                # Preserve the frozen C01 convention when train has no missing values.
                self.fill[j] = np.median(finite) if 0 < len(finite) < len(a) else 0.
        return self

    def encode(self, a):
        if not self.cats:
            out = _float(a)
        else:
            out = np.empty(a.shape, dtype=np.float64)
            for j in range(self.width):
                col = a[:, j]
                if j not in self.maps:
                    out[:, j] = _float(col)
                    continue
                mapping = self.maps[j]
                if isinstance(mapping, tuple) and col.dtype.kind in "biuf":
                    keys, ranks = mapping
                    if np.isinf(col).any():
                        raise ValueError("Infinite category")
                    indices = np.searchsorted(keys, col)
                    good = indices < len(keys)
                    good[good] &= keys[indices[good]] == col[good]
                    indices[~good] = len(keys)
                    out[:, j] = ranks[indices]
                else:
                    if isinstance(mapping, tuple):
                        keys, ranks = mapping
                        mapping = {_key(k): v for k, v in zip(keys, ranks[:-1], strict=True)}
                    out[:, j] = [mapping.get(_key(v), 0) for v in col]
        row, col = np.where(np.isnan(out))
        out[row, col] = self.fill[col]
        return out

    def transform(self, x):
        return self.encode(self.extract(x))
