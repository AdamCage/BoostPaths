"""Finite grammar. Tuples, not executable expressions, cross the JSON boundary."""

from dataclasses import dataclass
from math import perm
from typing import NamedTuple

import numpy as np
from numba import njit


class Operation(NamedTuple):
    name: str
    arity: int
    pattern: str
    symmetric: bool = False


OPS = (
    Operation("axis", 1, "{0}"),
    Operation("ratio", 2, "{0}/{1}"),
    Operation("sum", 2, "{0}+{1}", True),
    Operation("diff", 2, "{0}-{1}"),
    Operation("prod", 2, "{0}*{1}", True),
    Operation("absdiff", 2, "abs({0}-{1})", True),
    Operation("radius", 2, "{0}^2+{1}^2", True),
    Operation("diff_div", 3, "({0}-{1})/{2}"),
    Operation("sum_div", 3, "({0}+{1})/{2}", True),
    Operation("prod_div", 3, "({0}*{1})/{2}", True),
    Operation("diff_sum", 4, "({0}-{1})/({2}+{3})"),
    Operation("sum_sum", 4, "({0}+{1})/({2}+{3})", True),
)
ARITY = tuple(o.arity for o in OPS)
SYMMETRIC = tuple(o.symmetric for o in OPS)


@njit(cache=True)
def canonical(op, a, b=-1, c=-1, d=-1):
    if SYMMETRIC[op] and a > b:
        a, b = b, a
    if op >= 10 and c > d:
        c, d = d, c
    return (op, a, b, c, d)


@dataclass(frozen=True, order=True)
class Expression:
    op: str
    indices: tuple[int, ...]

    def __post_init__(self):
        code = tuple(o.name for o in OPS).index(self.op)
        ids = tuple(self.indices)
        if (
            len(ids) != ARITY[code]
            or len(set(ids)) != len(ids)
            or any(type(j) not in (int, np.int32, np.int64) or j < 0 for j in ids)
        ):
            raise ValueError(
                "Expected distinct nonnegative field indices of matching arity"
            )
        object.__setattr__(self, "indices", canonical(code, *ids)[1 : len(ids) + 1])

    @property
    def key(self):
        return (
            tuple(o.name for o in OPS).index(self.op),
            *self.indices,
            *([-1] * (4 - len(self.indices))),
        )

    @classmethod
    def from_key(cls, key):
        op = OPS[int(key[0])]
        return cls(op.name, tuple(map(int, key[1 : 1 + op.arity])))

    def __str__(self):
        return OPS[self.key[0]].pattern.format(*(f"x[{i}]" for i in self.indices))


def counts(p, order=4, ratio=False):
    """Sizes after commutative symmetries, before data-dependent screening."""
    return (
        (1 if ratio else 4) * perm(p, 2) if order >= 2 else 0,
        2 * perm(p, 3) if order >= 3 else 0,
        3 * perm(p, 4) // 4 if order >= 4 else 0,
    )


def tolerances(raw, relative=1.0e-12):
    return relative * np.max(np.where(np.isfinite(raw), np.abs(raw), 0.0), axis=0)


@njit(cache=True)
def scalar(key, x, raw, tol, positive):
    op, a, b, c, d = key
    if op == 0:
        v = x[a]
    else:
        u, w = raw[a], raw[b]
        if not np.isfinite(u) or not np.isfinite(w):
            return np.nan
        if op == 2:
            v = u + w
        elif op == 3:
            v = u - w
        elif op == 4:
            v = u * w
        elif op == 5:
            v = abs(u - w)
        elif op == 6:
            v = u * u + w * w
        else:
            if op == 1:
                num, den, eps = u, w, tol[b]
            else:
                num = u - w if op in (7, 10) else u * w if op == 9 else u + w
                den, eps = raw[c], tol[c]
                if op >= 10:
                    den += raw[d]
                    eps += tol[d]
            if not np.isfinite(den) or abs(den) <= eps or (positive and den < 0):
                return np.nan
            v = num / den
    return v if np.isfinite(v) else np.nan


@njit(cache=True)
def column(key, X, raw, rows, tol, positive):
    out = np.empty(len(rows))
    for j, i in enumerate(rows):
        out[j] = scalar(key, X[i], raw[i], tol, positive)
    return out


def evaluate(expr, raw, tol, positive=False):
    raw = np.asarray(raw, dtype=float, order="C")
    tol = np.asarray(tol, dtype=float)
    if (
        raw.ndim != 2
        or max(expr.indices) >= raw.shape[1]
        or tol.shape != (raw.shape[1],)
    ):
        raise ValueError("Field or tolerance mismatch")
    return column(expr.key, raw, raw, np.arange(len(raw)), tol, positive)
