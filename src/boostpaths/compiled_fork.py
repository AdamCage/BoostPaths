"""Exact inference on snapshots of ForkTableBoost with parent-dependent routing."""
from typing import NamedTuple

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .compiled_duo import CompiledDuo, _copy
from .direction_kernel import njit
from .fork_kernel import code, geometry
from .fork_table import ARITY, WEIGHTS, ForkTable, ForkTableBoost, coordinates
from .partition_table import _encode


class _Forks(NamedTuple):
    weight: np.ndarray
    bias: np.ndarray
    paths: np.ndarray
    levels: np.ndarray
    leaf: np.ndarray
    fields: np.ndarray
    field_offsets: np.ndarray
    parent: np.ndarray
    fanout: np.ndarray
    nodes: np.ndarray
    tests: np.ndarray
    route: np.ndarray
    values: np.ndarray
    coords: np.ndarray


def _pack(model):
    weights = _copy(model.weights_, np.float64)
    if (weights.shape != (6,) or len(model.estimators_) != 6 or not np.all(weights >= 0)
            or abs(weights.sum()-1) > 1e-10):
        raise ValueError("Invalid six-path model")
    cuts = tuple(_copy(c, np.float64) for c in model.estimators_[0][1])
    sizes = np.asarray([len(c)+1 for c in cuts])
    if (len(cuts) != model.n_features_in_ or np.any(sizes > 256)
            or any(c.ndim != 1 or not np.isfinite(c).all() or np.any(c[1:] <= c[:-1]) for c in cuts)):
        raise ValueError("Invalid bin boundaries")
    coords = coordinates(sizes)
    checked = set()
    bias, paths, levels, leaves, fields, field_offsets = [], [0], [0], [0], [], [0]
    parent, fanout, nodes, routes, values = [0], [], [], [], []
    for intercept, grid, bins, seq in model.estimators_:
        if (not np.isfinite(intercept) or not seq or not np.array_equal(bins, sizes)
                or any(not np.array_equal(a, b) for a, b in zip(cuts, grid, strict=True))):
            raise ValueError("All paths must use the same fitted grid")
        bias.append(intercept)
        for tree in seq:
            if not isinstance(tree, ForkTable):
                raise TypeError("Unsupported table type")
            if id(tree.coords) not in checked:
                if not np.array_equal(tree.coords, coords):
                    raise ValueError("Changed feature coordinates")
                checked.add(id(tree.coords))
            if (tree.fanout.ndim != 1 or tree.fanout.dtype.kind not in "iu" or len(tree.fanout) > 4
                    or tree.nodes.dtype.kind not in "iu" or tree.routes.dtype != np.uint8
                    or tree.nodes.shape[1:] != (5,) or tree.routes.ndim != 2 or tree.routes.shape[1] < 31
                    or len(tree.nodes) != len(tree.routes) or tree.fields.ndim != 1
                    or tree.fields.dtype.kind not in "iu" or len(tree.fields) > 6):
                raise ValueError("Invalid table schema")
            width, start = 1, 0
            for mult in tree.fanout:
                if not 2 <= mult <= 8 or width*int(mult) > 512:
                    raise ValueError("Invalid table fanout")
                parent.append(parent[-1]+width)
                fanout.append(mult)
                start += width
                width *= int(mult)
            if start != len(tree.nodes) or tree.values.shape != (width,) or not np.isfinite(tree.values).all():
                raise ValueError("Invalid table dimensions")
            levels.append(len(fanout))
            leaves.append(leaves[-1]+width)
            nodes.append(tree.nodes)
            if start:
                # The candidate dictionary can omit every high-cardinality column.
                # Keep the actual stride of each table until the routes are trimmed.
                routes.append(tree.routes)
            fields.append(tree.fields)
            field_offsets.append(field_offsets[-1]+len(tree.fields))
            values.append(tree.values)
        paths.append(len(values))

    desc = np.concatenate(nodes)
    if np.any(desc < 0) or np.any(desc[:, 0] >= len(ARITY)) or np.any(desc[:, 1:] >= len(sizes)):
        raise ValueError("Invalid node descriptor")
    # Treat a descriptor as one fixed-size byte key rather than sorting five columns separately.
    desc = np.ascontiguousarray(desc, dtype=np.int32)
    _, first, index = np.unique(desc.view("V20").ravel(), return_index=True, return_inverse=True)
    tests = desc[first]
    active = np.arange(4)[None, :] < np.take(ARITY, desc[:, 0])[:, None]
    for t, cols in enumerate(fields):
        sl = slice(parent[levels[t]], parent[levels[t+1]])
        if not np.array_equal(cols, np.unique(desc[sl, 1:][active[sl]])):
            raise ValueError("Tree fields disagree with its nodes")
    # Unused parents still advance to child zero. Their route requires one byte.
    lengths = np.take([1, 1, 16, 8, 16, 31, 31, 31, 31], desc[:, 0])
    axis = desc[:, 0] == 1
    lengths[axis] = sizes[desc[axis, 1]]
    links = np.column_stack((index, np.cumsum(lengths)-lengths))
    if routes:
        stride = max(a.shape[1] for a in routes)
        compact = np.empty((len(desc), stride), np.uint8)
        origin = 0
        for a in routes:
            end = origin+len(a)
            if lengths[origin:end].max() > a.shape[1]:
                raise ValueError("Incomplete route")
            compact[origin:end, :a.shape[1]] = a
            compact[origin:end, a.shape[1]:] = 0
            origin = end
        if (np.any(compact.max(1) >= np.repeat(fanout, np.diff(parent)))
                or np.any(compact[desc[:, 0] == 0, 0])):
            raise ValueError("Invalid branch number")
        routes = compact[np.arange(stride) < lengths[:, None]]
    return cuts, _Forks(weights, _copy(bias, np.float64), _copy(paths, np.int64),
                         _copy(levels, np.int64), _copy(leaves, np.int64), _copy(np.concatenate(fields), np.int64),
                         _copy(field_offsets, np.int64), _copy(parent, np.int64), _copy(fanout, np.int64),
                         _copy(links, np.int64), _copy(tests), _copy(routes, np.uint8),
                         _copy(np.concatenate(values), np.float64), _copy(coords))


@njit(cache=True, fastmath=False)
def _score(p, x):
    # Compute each descriptor once per row. Keep the dictionary buffer bounded.
    n = x.shape[1]
    batch = min(n, max(32, min(4096, 2**20//max(1, len(p.tests)))))
    codes = np.empty((len(p.tests), batch), np.uint8)
    out, f, cells = np.zeros(n), np.empty(batch), np.empty(batch, np.int64)
    for start in range(0, n, batch):
        size = min(batch, n-start)
        for j in range(len(p.tests)):
            item = p.tests[j]
            if item[0] == 0:
                codes[j, :size] = 0
            elif item[0] == 1:
                codes[j, :size] = x[item[1], start:start+size]
            else:
                for i in range(size):
                    codes[j, i] = code(x, p.coords, item, start+i)
        for a in range(len(p.weight)):
            f[:size] = p.bias[a]
            for t in range(p.paths[a], p.paths[a+1]):
                cells[:size] = 0
                for level in range(p.levels[t], p.levels[t+1]):
                    base, radix = p.parent[level], p.fanout[level]
                    for i in range(size):
                        node = base+cells[i]
                        col, pos = p.nodes[node, 0], p.nodes[node, 1]
                        cells[i] = cells[i]*radix + p.route[pos+codes[col, i]]
                for i in range(size):
                    f[i] += p.values[p.leaf[t]+cells[i]]
            for i in range(size):
                out[start+i] += p.weight[a]*f[i]
    return out


@njit(cache=True, fastmath=False)
def _terms(p, x, r, groups):
    (weight, _, paths, levels, leaf, fields, field_offsets, parent, fanout, nodes, tests, route, values, coords) = p
    n = x.shape[1]
    out = np.zeros((n, int(groups.max())+1))
    tmp = np.empty_like(out)
    cells, games = np.empty(64, np.int64), np.empty(64)
    flags, used = np.zeros(len(groups), np.int64), np.zeros(4, np.int64)
    for a in range(len(weight)):
        tmp[:] = 0.
        for t in range(paths[a], paths[a+1]):
            active_cols = fields[field_offsets[t]:field_offsets[t+1]]
            active = np.unique(groups[active_cols])
            m = len(active)
            if m == 0:
                continue
            for j in active_cols:
                for bit in range(m):
                    if active[bit] == groups[j]:
                        flags[j] = 1 << bit
                        break
            first, end, seen = levels[t], levels[t+1], 0
            for level in range(first, end):
                for node in range(parent[level], parent[level+1]):
                    test = tests[nodes[node, 0]]
                    for k in range(1, ARITY[test[0]]+1):
                        seen |= flags[test[k]]
                used[level-first] = seen
            for i in range(n):
                changed = 0
                for j in active_cols:
                    if x[j, i] != r[j]:
                        changed |= flags[j]
                if changed == 0:
                    continue
                # Only branch on groups that both changed and have appeared so far.
                # Descending subsets keep the old parent valid for all new children.
                cells[0], old = 0, 0
                for level in range(first, end):
                    expanded = changed & used[level-first]
                    mask = expanded
                    while True:
                        cell = cells[mask & old]
                        node = parent[level]+cell
                        tid = nodes[node, 0]
                        kind, j = tests[tid, 0], tests[tid, 1]
                        b = 0
                        if kind:
                            raw = x[j, i] if flags[j] & mask else r[j]
                            b = int(raw)
                            if kind > 1:
                                k = tests[tid, 2]
                                u = int(coords[j, raw])
                                v = int(coords[k, x[k, i] if flags[k] & mask else r[k]])
                                cc, dd = 0, 0
                                if kind == 3 or kind == 4:
                                    k = tests[tid, 3]
                                    cc = int(coords[k, x[k, i] if flags[k] & mask else r[k]])
                                if kind == 4:
                                    k = tests[tid, 4]
                                    dd = int(coords[k, x[k, i] if flags[k] & mask else r[k]])
                                b = geometry(kind, u, v, cc, dd)
                        cells[mask] = cell*fanout[level]+route[nodes[node, 1]+b]
                        if not mask:
                            break
                        mask = (mask-1) & expanded
                    old = expanded
                for mask in range(1 << m):
                    games[mask] = values[leaf[t]+cells[mask & changed]]
                for j in range(m):
                    bit, delta = 1 << j, 0.
                    if changed & bit:
                        for mask in range(1 << m):
                            if not mask & bit:
                                delta += WEIGHTS[m, mask]*(games[mask | bit]-games[mask])
                        tmp[i, active[j]] += delta
        for i in range(n):
            for j in range(out.shape[1]):
                out[i, j] += weight[a]*tmp[i, j]
    return out


class CompiledFork(CompiledDuo):
    """Frozen copy of a trained ForkTableBoost, including all six fitted paths."""

    def capture(self, model):
        if not isinstance(model, ForkTableBoost):
            raise TypeError("Expected ForkTableBoost")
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

    def decision_function(self, X):
        bins = self._bins(X)
        return _score(self._packed, bins)

    def predict(self, X):
        f = self.decision_function(X)
        return self.classes_[(f > 0).astype(int)]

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
