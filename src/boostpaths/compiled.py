"""Inference-only snapshots for ContrastBoost and PulseBoost path models.

The Numba kernel visits each row once. No alternative is retrained or pruned.
In an installation without Numba the same loops run as plain Python.
"""
from math import tanh
from typing import NamedTuple

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted, validate_data

from .contrast import ContrastBoost
from .direction_kernel import njit
from .pathcontrast import PathContrastBoost


_TREE, _PRODUCT, _LINEAR, _TANH, _SPECTRAL = range(5)
_KINDS = {"product2": _PRODUCT, "product3": _PRODUCT, "product4": _PRODUCT,
          "linear": _LINEAR, "neuron": _TANH, "state": _TANH, "spectral": _SPECTRAL}


class _Packed(NamedTuple):
    end: np.ndarray
    weight: np.ndarray
    bias: np.ndarray
    smooth: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    node: np.ndarray
    column: np.ndarray
    cut: np.ndarray
    leaf: np.ndarray
    value: np.ndarray
    kind: np.ndarray
    block: np.ndarray
    feature: np.ndarray
    w: np.ndarray
    v: np.ndarray
    state: np.ndarray
    slope: np.ndarray
    offset: np.ndarray


@njit(cache=True, fastmath=False, inline="always")
def _leaf(x, i, column, cut, first, stop):
    leaf = 0
    for k in range(first, stop):
        leaf |= int(x[i, column[k]] > cut[k]) << (k - first)
    return leaf


@njit(cache=True, fastmath=False)
def _trees(x, column, cut, values, bias, depth):
    """Single fixed-depth path. No projections, paths or direction dispatch."""
    result = np.empty(len(x))
    for i in range(len(x)):
        f = bias
        for t in range(len(values) >> depth):
            first = t * depth
            leaf = _leaf(x, i, column, cut, first, first + depth)
            f += values[(t << depth) + leaf]
        result[i] = f
    return result


@njit(cache=True, fastmath=False)
def _predict(x, packed):
    n, p = x.shape
    result = np.empty(n)
    z = np.empty(p)
    for i in range(n):
        prediction = 0.0
        start = 0
        for path in range(len(packed.end)):
            if packed.smooth[path]:
                for j in range(p):
                    k = path * p + j
                    u = (x[i, j] - packed.center[k]) / packed.scale[k]
                    z[j] = min(4.0, max(-4.0, u))
            f = packed.bias[path]
            for t in range(start, packed.end[path]):
                leaf = _leaf(x, i, packed.column, packed.cut, packed.node[t], packed.node[t + 1])
                delta = packed.value[packed.leaf[t] + leaf]
                kind = packed.kind[t]
                if kind != _TREE:
                    a, b = packed.block[t], packed.block[t + 1]
                    if kind == _PRODUCT:
                        raw = 1.0
                        for k in range(a, b):
                            if x[i, packed.feature[k]] <= packed.w[k]:
                                raw = -raw
                    elif kind == _SPECTRAL:
                        left, right = 0.0, 0.0
                        for k in range(a, b):
                            val = z[packed.feature[k]]
                            left += val * packed.w[k]
                            right += val * packed.v[k]
                        raw = tanh(left * left - right * right)
                    else:
                        raw = 0.0
                        for k in range(a, b):
                            raw += z[packed.feature[k]] * packed.w[k]
                        if kind == _TANH:
                            # The recurrent input is the margin BEFORE the current tree.
                            raw = tanh(raw + packed.state[t] * f)
                    delta += packed.offset[t] + packed.slope[t] * raw
                f += delta
            start = packed.end[path]
            prediction += packed.weight[path] * f
        result[i] = prediction
    return result


def _columns(columns, p):
    cols = np.asarray(columns)
    if (cols.ndim != 1 or cols.dtype.kind not in "iu" or np.any(cols < 0)
            or np.any(cols >= p)):
        raise ValueError("Invalid feature indices in fitted model")
    return cols


def _frozen(values, dtype=np.float64):
    result = np.array(values, dtype=dtype, copy=True)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError("Expected finite one-dimensional model parameters")
    result.flags.writeable = False
    return result


def _pack(paths, weights, p):
    end, bias, smooth, center, scale = [], [], [], [], []
    node, column, cut, leaf, value = [0], [], [], [], []
    kind, block, feature, w, v = [], [0], [], [], []
    state, slope, offset = [], [], []
    for path in paths:
        if (path.n_features_in_ != p or path.center_.shape != (p,) or path.scale_.shape != (p,)
                or np.any(path.scale_ <= 0)):
            raise ValueError("Invalid path normalization")
        center.extend(path.center_)
        scale.extend(path.scale_)
        bias.append(path.intercept_)
        smooth.append(False)
        for step in path.steps_:
            tree, alt = step.tree, step.challenger
            cols = _columns(tree.columns, p)
            if (len(cols) > 8 or tree.cuts.shape != cols.shape
                    or tree.values.shape != (1 << len(cols),)):
                raise ValueError("Invalid tree shape")
            column.extend(cols)
            cut.extend(tree.cuts)
            node.append(len(column))
            leaf.append(len(value))
            value.extend(tree.values)
            if alt is None:
                kind.append(_TREE)
            else:
                if alt.kind not in _KINDS:
                    raise ValueError(f"Unknown direction: {alt.kind}")
                code = _KINDS[alt.kind]
                kind.append(code)
                cols = _columns(alt.columns, p)
                shape = (2, len(cols)) if code == _SPECTRAL else cols.shape
                if alt.weights.shape != shape:
                    raise ValueError("Invalid projection shape")
                smooth[-1] |= code != _PRODUCT
                feature.extend(cols)
                w.extend(alt.weights[0] if code == _SPECTRAL else alt.weights)
                v.extend(alt.weights[1] if code == _SPECTRAL else [0.0] * len(cols))
            block.append(len(feature))
            state.append(alt.state if alt is not None else 0.0)
            slope.append(alt.slope if alt is not None else 0.0)
            offset.append(alt.offset if alt is not None else 0.0)
        end.append(len(kind))
    if len(end) != len(weights):
        raise ValueError("Mismatched path weights")
    return _Packed(
        _frozen(end, np.int64), _frozen(weights), _frozen(bias), _frozen(smooth, np.bool_),
        _frozen(center), _frozen(scale), _frozen(node, np.int64), _frozen(column, np.int64),
        _frozen(cut), _frozen(leaf, np.int64), _frozen(value), _frozen(kind, np.int8),
        _frozen(block, np.int64), _frozen(feature, np.int64), _frozen(w), _frozen(v),
        _frozen(state), _frozen(slope), _frozen(offset),
    )


class CompiledPredictor:
    """A fixed snapshot. Recompile after refitting the original estimator."""

    def __init__(self, model):
        if isinstance(model, PathContrastBoost):
            check_is_fitted(model, "estimators_")
            paths, weights = model.estimators_, model.weights_
        elif isinstance(model, ContrastBoost):
            check_is_fitted(model, "steps_")
            paths, weights = [model], [1.0]
        else:
            raise TypeError("Expected a fitted ContrastBoost, PulsePath, PathContrastBoost or PulseBoost")
        self.n_features_in_ = model.n_features_in_
        self.classes_ = model.classes_.copy()
        self._schema = BaseEstimator()
        self._schema.n_features_in_ = self.n_features_in_
        if hasattr(model, "feature_names_in_"):
            self.feature_names_in_ = model.feature_names_in_.copy()
            self._schema.feature_names_in_ = self.feature_names_in_
        self._data = _pack(paths, weights, self.n_features_in_)
        self._depth = None
        if len(paths) == 1 and not self._data.kind.any():
            depths = np.diff(self._data.node)
            if len(depths) and (depths == depths[0]).all():
                self._depth = int(depths[0])
        self.nbytes_ = sum(a.nbytes for a in self._data)

    def decision_function(self, X):
        x = validate_data(self._schema, X, reset=False, dtype=np.float64, order="C")
        if self._depth is not None:
            p = self._data
            return _trees(x, p.column, p.cut, p.value, p.bias[0], self._depth)
        return _predict(x, self._data)

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1 - p, p))

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


def compile_predictor(model):
    """Pack a fitted model without changing it. The first call may trigger JIT."""
    return CompiledPredictor(model)
