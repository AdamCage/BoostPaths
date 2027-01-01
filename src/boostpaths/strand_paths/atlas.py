"""A dictionary of one-, two- and three-field equality kernels and their readout."""
from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np

from ..canopy_paths.model import _cuts
from ..loom_paths.encoding import _lookup
from .moments import moments
from .solver import components, logit_tables


@dataclass
class Key:
    fields: tuple
    # (categorical marker, sorted values or quantile cutpoints)
    specs: tuple
    sizes: tuple
    seen: np.ndarray
    support: np.ndarray
    count: bool

    @property
    def block(self):
        return 2 if self.count else int(len(self.fields) > 1)

    @property
    def width(self):
        return int(self.support.max()).bit_length()+1 if self.count else len(self.seen)

    def coordinates(self, x):
        out = []
        for f, (category, edges) in zip(self.fields, self.specs, strict=True):
            col = x[:, f]
            out.append(_lookup(edges, col) if category else np.searchsorted(edges, col))
        return out

    def address(self, columns):
        code = _pack(columns, self.sizes)
        pos = _lookup(self.seen, code)
        return _bucket(self.support[pos]) if self.count else pos


def _pack(columns, sizes):
    value = np.zeros_like(columns[0], dtype=np.int64)
    for col, size in zip(columns, sizes, strict=True):
        # The extra digit handles categories absent at training.
        value = value*(size+1)+col
    return value


def _bucket(count):
    return np.floor(np.log2(count+1.)).astype(np.int64)


def _atoms(x, cats):
    singles, shared = [], {}
    for j in range(x.shape[1]):
        col = x[:, j]
        if j in cats:
            values, ix = np.unique(col, return_inverse=True)
            entry = (True, values), ix.ravel(), len(values)
            singles.append((j, entry))
            shared[j] = entry
        else:
            for bins in (4, 8, 16, 64):
                cuts = _cuts(col, bins)
                entry = (False, cuts), np.searchsorted(cuts, col), len(cuts)+1
                if bins == 8:
                    shared[j] = entry
                else:
                    singles.append((j, entry))
    return singles, shared


def _token(ix):
    """Canonical training partition, independent of external key names."""
    unique, inv = np.unique(ix, return_inverse=True)
    first = np.full(len(unique), len(ix), np.int64)
    np.minimum.at(first, inv, np.arange(len(ix)))
    return first[inv].tobytes()


def bank(x, cats, y, g):
    """Deduplicate equivalent partitions. All labels used here are training labels."""
    singles, shared = _atoms(x, cats)
    specs, labels, used = [], [], set()

    def insert(key, ix):
        # Number cells by first occurrence, independent of external key names.
        size = len(np.unique(ix))
        if size <= 1 or size == len(ix):
            return
        token = _token(ix)
        if token not in used:
            used.add(token)
            specs.append(key)
            labels.append(ix)

    def add(fields, atoms):
        raw, cols, sizes = zip(*atoms)
        limit = 1
        for width in sizes:
            limit *= width+1
        if limit > np.iinfo(np.int64).max:
            raise ValueError("Too many cells for the packed identifier")
        seen, ix = np.unique(_pack(cols, sizes), return_inverse=True)
        ix = ix.ravel()
        distinct = np.unique(g*len(seen)+ix) % len(seen)
        counts = np.r_[np.bincount(distinct, minlength=len(seen)), 0]
        if counts.max() < 2:
            return
        args = (fields, raw, sizes, seen, counts)
        insert(Key(*args, False), ix)
        if any(f in cats and shared[f][-1] > 2 for f in fields):
            insert(Key(*args, True), _bucket(counts[ix]-1))

    for f, atom in singles:
        add((f,), [atom])
    distinct = {}
    for j in shared:
        if shared[j][-1] > 1:
            distinct.setdefault(_token(shared[j][1]), j)
    candidates = list(distinct.values())
    if len(candidates) > 12:
        # A fixed cap on the field search. The scores are supervised, so
        # fixed-dictionary null results do not give a guarantee for this screen.
        rank = np.zeros(x.shape[1])
        if labels:
            c, b = moments(np.column_stack(labels), y, g)
            for key, r, v in zip(specs, b, c.diagonal(), strict=True):
                f = key.fields[0]
                rank[f] = max(rank[f], r/np.sqrt(max(1.e-6, v)))
        candidates = sorted(sorted(candidates, key=lambda a: (-rank[a], a))[:12])
    for fields in combinations(candidates, 2):
        add(fields, [shared[j] for j in fields])
    high = [j for j in candidates if j in cats and shared[j][-1] >= 16]
    for fields in combinations(high[:9], 3):
        add(fields, [shared[j] for j in fields])
    return specs, np.column_stack(labels) if labels else np.empty((len(x), 0), np.int64)


class Readout:
    """Direct tables and recurrence buckets, grouped by the type of effect."""

    def __init__(self, keys, tables):
        self.terms = [(keys[i], np.r_[v, 0.]) for i, v in tables.items()]

    def predict(self, x):
        result = np.zeros((len(x), 3))
        for key, value in self.terms:
            result[:, key.block] += value[key.address(key.coordinates(x))]
        return result

    def explain(self, x, ref):
        """Reference Shapley values for the three output blocks on the input fields."""
        out = np.zeros((*x.shape, 3))
        for key, value in self.terms:
            a = key.coordinates(x)
            b = key.coordinates(ref[None])
            m = len(a)
            games = []
            for mask in range(1 << m):
                columns = [a[j] if mask & (1 << j) else b[j] for j in range(m)]
                games.append(value[key.address(columns)])
            for j, field in enumerate(key.fields):
                bit = 1 << j
                for mask in range(1 << m):
                    if not mask & bit:
                        diff = games[mask+bit]-games[mask]
                        out[:, field, key.block] += diff/(m*comb(m-1, mask.bit_count()))
        return out


def train(x, y, cats, g, policies):
    """Moments and logit fit are shared over both validation directions."""
    keys, codes = bank(x, set(cats), y, g)
    if keys:
        c, b = moments(codes, y, g)
    else:
        c, b = np.empty((0, 0)), np.empty(0)
    prior = float(np.mean(np.bincount(g, y)/np.bincount(g)))
    width = [key.width for key in keys]
    desc = dict(prior=prior, groups=int(g.max()+1), columns=[
        [list(map(int, key.fields)), key.block, size] for key, size in zip(keys, width, strict=True)],
        norms=np.maximum(0., c.diagonal()).tolist(), rhs=b.tolist(), fits={})
    result = {}
    for name in policies:
        if name == "tree":
            result[name] = Readout(keys, {})
            continue
        take = np.array([name != "single" or len(k.fields) == 1 for k in keys], dtype=bool)
        theta = np.zeros(len(keys))
        theta[take], trace = components(c[np.ix_(take, take)], b[take], prior, diagonal=name == "diagonal")
        tables, logistic = logit_tables(codes, width, y, g, theta, prior)
        result[name] = Readout(keys, tables)
        desc["fits"][name] = dict(theta=theta.tolist(), components=trace, logistic=logistic)
    return result, desc
