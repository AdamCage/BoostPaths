"""Inference-only copy of fitted DuoTableBoost and StableDuoBoost tables.

Each route entry addresses the next gate's row, or the tree's final value.
The scorer and exact single-reference Shapley evaluator share those entries.
"""
from math import comb
from numbers import Integral
from typing import NamedTuple

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted, validate_data

from .branch_table import BranchTable
from .direction_kernel import njit
from .duo_table import DuoTableBoost, GridTree
from .partition_table import _encode


class _Tables(NamedTuple):
    weight: np.ndarray
    bias: np.ndarray
    path: np.ndarray   # half-open tree ranges
    tree: np.ndarray   # half-open gate ranges
    leaf: np.ndarray   # initial value offset for each tree
    first: np.ndarray
    second: np.ndarray
    start: np.ndarray
    route: np.ndarray
    value: np.ndarray
    size: np.ndarray


def _copy(values, dtype=None):
    a = np.array(values, dtype=dtype, order="C", copy=True)
    a.flags.writeable = False
    return a


def _pack(model):
    weights = _copy(model.weights_, np.float64)
    if (weights.shape != (6,) or len(model.estimators_) != 6 or not np.all(weights >= 0)
            or abs(weights.sum()-1) > 1e-10):
        raise ValueError("Invalid six-path model")
    cuts = tuple(_copy(c, np.float64) for c in model.estimators_[0][1])
    sizes = _copy([len(c)+1 for c in cuts], np.int64)
    if (len(cuts) != model.n_features_in_ or np.any(sizes > 256) or
            any(c.ndim != 1 or not np.isfinite(c).all() or np.any(c[1:] <= c[:-1]) for c in cuts)):
        raise ValueError("Invalid feature grid")
    bias, paths, trees, leaves = [], [0], [0], []
    primary, secondary, starts, routes, values = [], [], [], [], []
    offset = value_offset = 0
    for intercept, grid, bins, seq in model.estimators_:
        if (not np.isfinite(intercept) or not seq or not np.array_equal(bins, sizes)
                or any(not np.array_equal(a, b) for a, b in zip(cuts, grid, strict=True))):
            raise ValueError("All paths must use the same fitted grid")
        bias.append(intercept)
        for table in seq:
            if isinstance(table, GridTree):
                gates = table.gates
                if not np.array_equal(table.sizes, sizes):
                    raise ValueError("Inconsistent pair grid")
            elif isinstance(table, BranchTable):
                gates = [(j, -1, route, count) for j, route, count in table.gates]
            else:
                raise TypeError("Unsupported table type")
            width = 1
            active = set()
            blocks = []
            for j, k, route, count in gates:
                if (not all(isinstance(v, Integral) for v in (j, k, count)) or
                        not 0 <= j < len(sizes) or not -1 <= k < len(sizes) or not 1 <= count <= 512):
                    raise ValueError("Invalid gate index or fanout")
                active.add(j)
                if k >= 0:
                    active.add(k)
                stride = 16 if k >= 0 else int(sizes[j])
                if (len(active) > 5 or route.shape != (width, stride) or route.dtype.kind not in "iu"
                        or route.min() < 0 or route.max() >= count or width*count > 512):
                    raise ValueError("Invalid gate shape, support or route")
                blocks.append((route, width, int(count), stride))
                width *= int(count)
                primary.append(j)
                secondary.append(k)
            for i, (route, parents, count, stride) in enumerate(blocks):
                next_stride = blocks[i+1][-1] if i+1 < len(blocks) else 1
                if parents*count*next_stride > 65536:
                    raise ValueError("Route offset exceeds uint16 range")
                starts.append(offset)
                index = np.arange(parents, dtype=np.uint16)[:, None]*count + route.astype(np.uint16)
                routes.append((index*next_stride).ravel())
                offset += parents*stride
            if table.values.shape != (width,) or not np.isfinite(table.values).all():
                raise ValueError("Invalid leaf values")
            values.append(table.values)
            leaves.append(value_offset)
            value_offset += width
            trees.append(len(primary))
        paths.append(len(leaves))
    packed = _Tables(weights, _copy(bias, np.float64),
                     *(_copy(a, np.int64) for a in (paths, trees, leaves, primary, secondary, starts)),
                     _copy(np.concatenate(routes) if routes else [], np.uint16),
                     _copy(np.concatenate(values), np.float64), sizes)
    return cuts, packed


@njit(cache=True, fastmath=False, inline="always")
def _joint(a, b, na, nb):
    return 4*(4*int(a)//na) + 4*int(b)//nb


@njit(cache=True, fastmath=False)
def _score(p, x):
    n = x.shape[1]
    out, f, cells = np.zeros(n), np.empty(n), np.empty(n, np.uint16)
    route, start = p.route, p.start
    for path in range(len(p.weight)):
        f[:] = p.bias[path]
        for t in range(p.path[path], p.path[path+1]):
            first, end, leaf = p.tree[t], p.tree[t+1], p.leaf[t]
            # The common four-level axis case needs no intermediate row buffers.
            if (end-first == 4 and p.second[first] < 0 and p.second[first+1] < 0
                    and p.second[first+2] < 0 and p.second[first+3] < 0):
                a, b = x[p.first[first]], x[p.first[first+1]]
                c, d = x[p.first[first+2]], x[p.first[first+3]]
                i0, i1, i2, i3 = start[first], start[first+1], start[first+2], start[first+3]
                for i in range(n):
                    idx = route[i0+a[i]]
                    idx = route[i1+idx+b[i]]
                    idx = route[i2+idx+c[i]]
                    idx = route[i3+idx+d[i]]
                    f[i] += p.value[leaf+idx]
            else:
                cells[:] = 0
                for h in range(first, end):
                    j, k, pos = p.first[h], p.second[h], start[h]
                    if k < 0:
                        for i in range(n):
                            cells[i] = route[pos+cells[i]+x[j, i]]
                    else:
                        for i in range(n):
                            z = _joint(x[j, i], x[k, i], p.size[j], p.size[k])
                            cells[i] = route[pos+cells[i]+z]
                for i in range(n):
                    f[i] += p.value[leaf+cells[i]]
        for i in range(n):
            out[i] += p.weight[path]*f[i]
    return out


# Masks are traversed in the same order as in BranchTable and GridTree.
_DENOM = np.ones((6, 32))
for _m in range(1, 6):
    for _s in range((1 << _m)-1):
        _DENOM[_m, _s] = _m*comb(_m-1, _s.bit_count())


@njit(cache=True, fastmath=False)
def _terms(p, x, r, groups):
    n, fields = x.shape[1], int(groups.max())+1
    out = np.zeros((n, fields))
    tmp = np.empty_like(out)
    active, flag, value = np.empty(5, np.int64), np.zeros(fields, np.int64), np.empty(32)
    cells = np.empty(32, np.int64)
    for path in range(len(p.weight)):
        tmp[:] = 0.
        for t in range(p.path[path], p.path[path+1]):
            first, end = p.tree[t], p.tree[t+1]
            if first == end:
                continue
            m = 0
            for h in range(first, end):
                for col in (p.first[h], p.second[h]):
                    if col >= 0 and not flag[groups[col]]:
                        field = groups[col]
                        j = m
                        while j and active[j-1] > field:
                            active[j] = active[j-1]
                            j -= 1
                        active[j] = field
                        flag[field] = 1
                        m += 1
            for j in range(m):
                flag[active[j]] = 1 << j
            for i in range(n):
                # All coalitions that agree on groups already seen share a state.
                # Descending subsets visit new entries before their parent is overwritten.
                used, cells[0] = 0, 0
                for h in range(first, end):
                    j, k, pos = p.first[h], p.second[h], p.start[h]
                    left = flag[groups[j]]
                    if k < 0:
                        mask = used
                        while True:
                            offset = pos+cells[mask]
                            if not used & left:
                                cells[mask | left] = p.route[offset+x[j, i]]
                            cells[mask] = p.route[offset+(x[j, i] if mask & left else r[j])]
                            if not mask:
                                break
                            mask = (mask-1) & used
                        used |= left
                    else:
                        right = flag[groups[k]]
                        expanded = used | left | right
                        mask = expanded
                        while True:
                            a = x[j, i] if mask & left else r[j]
                            b = x[k, i] if mask & right else r[k]
                            code = _joint(a, b, p.size[j], p.size[k])
                            cells[mask] = p.route[pos+cells[mask & used]+code]
                            if not mask:
                                break
                            mask = (mask-1) & expanded
                        used = expanded
                for mask in range(1 << m):
                    value[mask] = p.value[p.leaf[t]+cells[mask]]
                for j in range(m):
                    field, bit = active[j], 1 << j
                    acc = tmp[i, field]
                    for mask in range(1 << m):
                        if not mask & bit:
                            acc += (value[mask | bit]-value[mask])/_DENOM[m, mask]
                    tmp[i, field] = acc
            for j in range(m):
                flag[active[j]] = 0
        for i in range(n):
            for j in range(fields):
                out[i, j] += p.weight[path]*tmp[i, j]
    return out


class CompiledDuo(BaseEstimator):
    """Snapshot a fitted DuoTableBoost or StableDuoBoost. Recapture after a refit.

    All six paths are retained, including zero and subnormal weights. Exact
    Shapley values use the requested reference on the logit scale. Repeated
    input groups are switched together, including the two halves of a pair.
    """

    def capture(self, model):
        if not isinstance(model, DuoTableBoost):
            raise TypeError("Expected DuoTableBoost or StableDuoBoost")
        check_is_fitted(model, "estimators_")
        cuts, packed = _pack(model)
        self.n_features_in_ = model.n_features_in_
        if hasattr(model, "feature_names_in_"):
            self.feature_names_in_ = _copy(model.feature_names_in_)
        else:
            self.__dict__.pop("feature_names_in_", None)
        self.center_, self.classes_ = _copy(model.center_), _copy(model.classes_)
        self._cuts, self._packed = cuts, packed
        self.nbytes_ = sum(a.nbytes for a in (*cuts, *packed, self.center_, self.classes_))
        return self

    def _bins(self, x):
        if not hasattr(self, "_packed"):
            raise NotFittedError("Call capture on a fitted Duo model first")
        return _encode(validate_data(self, x, reset=False, dtype=float, order="C"), self._cuts)

    def decision_function(self, X):
        bins = self._bins(X)
        return _score(self._packed, bins)

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1-p, p))

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    def explain(self, X, *, reference=None, groups=None):
        bins = self._bins(X)
        ref = self.center_ if reference is None else np.asarray(reference, dtype=float)
        if ref.shape != self.center_.shape or not np.isfinite(ref).all():
            raise ValueError("Expected a finite reference row")
        g = np.arange(self.n_features_in_) if groups is None else np.asarray(groups)
        if (g.shape != ref.shape or g.dtype.kind not in "iu"
                or not np.array_equal(np.unique(g), np.arange(len(np.unique(g))))):
            raise ValueError("Expected consecutive group IDs starting at zero")
        r = _encode(ref[None, :], self._cuts)
        return _score(self._packed, r)[0], _terms(self._packed, bins, r[:, 0], np.ascontiguousarray(g, np.int64))
