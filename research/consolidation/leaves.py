"""Synthetic audit of Hessian-centred jumps versus Newton leaf values.

No external data. For each training trajectory, compare both parameterisations
on the same first and last tree, conditional on the same incoming logits.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from boostpaths.angle_paths.model import AnglePath
from boostpaths.canopy_paths.model import CanopyBoost, _encode
from .inventory import OUT, write

DEST = OUT / "leaves"
CASES = ("noise", "threshold", "weak_xor", "extra", "rescale", "rare", "copies", "future")
SEEDS = range(266701, 266709)
PARAMS = dict(n_estimators=32, max_depth=6, learning_rate=.12,
              min_leaf=16, max_bins=128, l2=2.)
TOL = 1.e-10


def basis(nodes, h):
    """Columns are intercept then right contrasts, in DFS order.

    nodes are *terminal* binary heap indices. Row order is free. The matrix
    depends only on the occupied partition and aggregate leaf Hessians.
    """
    nodes, h = np.asarray(nodes), np.asarray(h, dtype=float)
    if (nodes.ndim != 1 or len(nodes) == 0 or nodes.dtype.kind not in "iu"
            or (nodes < 0).any() or h.shape != nodes.shape
            or not np.isfinite(h).all() or (h <= 0.).any()):
        raise ValueError("Nonempty terminal nodes with positive finite Hessians required")
    desc = defaultdict(list)
    for i, leaf in enumerate(nodes):
        k = int(leaf)
        while True:
            desc[k].append(i)
            if not k:
                break
            k = (k-1)//2
    terminal = set(map(int, nodes))
    if len(terminal) != len(nodes):
        raise ValueError("Repeated terminal node")
    t = np.zeros((len(nodes), len(nodes)))
    t[:, 0] = 1.
    column = 1

    def fill(k):
        nonlocal column
        if k in terminal:
            if len(desc[k]) > 1:
                raise ValueError("Terminal node cannot have descendants")
            return
        left, right = 2*k+1, 2*k+2
        if not desc[left] or not desc[right]:
            raise ValueError("Missing subtree")
        l, r = desc[left], desc[right]
        fraction = h[r].sum() / h[desc[k]].sum()
        t[l, column], t[r, column] = -fraction, 1.-fraction
        column += 1
        fill(left)
        fill(right)

    fill(0)
    return t


def solve(nodes, g, h, reg):
    """Four equivalent-coordinate or different-penalty solves, before shrinkage."""
    g, h = np.asarray(g, dtype=float), np.asarray(h, dtype=float)
    t = basis(nodes, h)
    if g.shape != h.shape or not np.isfinite(g).all() or not (0 <= reg < math.inf):
        raise ValueError("Invalid gradient or penalty")
    a = t.T @ (h[:, None] * t)
    score = t.T @ g
    err = np.abs(a - np.diag(np.diag(a))).max()
    # Independent leaf ridge and its exact expression in jump coordinates.
    leaf = g / (h + reg)
    same_leaf = t @ np.linalg.solve(a + reg * (t.T @ t), score)
    # Independent jump ridge and its exact expression in leaf coordinates.
    jump = t @ (score / (np.diag(a) + reg))
    s = np.linalg.inv(t)
    same_jump = np.linalg.solve(np.diag(h) + reg * (s.T @ s), g)
    return leaf, jump, same_leaf, same_jump, err


def sample(case, seed):
    """Paired training and future laws. No Bernoulli noise in the risk estimate."""
    if case not in CASES:
        raise ValueError(case)
    rng = np.random.default_rng(seed)
    n = 768
    x = rng.standard_normal((n+2048, 24))
    raw = 1.6*np.where(x[:, 0] > .15, 1., -1.)
    if case == "noise":
        raw.fill(0.)
    elif case == "weak_xor":
        a, b = np.where(x[:, :2].T > 0., 1., -1.)
        raw = -2.*a*b + .1*(a+b)
    elif case == "rescale":
        x[:, 0] = x[:, 0] * 1.e5 + 13.
        x[:, 1] = x[:, 1] * 1.e-4 - .3
    elif case == "rare":
        x[:, 1] = x[:, 1] > 1.88
        raw = .3*raw + 2.8*x[:, 1]
    elif case == "future":
        # Only the future boundary moves. Training and thresholds are unchanged.
        raw[n:] = 1.6*np.where(x[n:, 0] > .8, 1., -1.)
    x = x[:, :24 if case == "extra" else 2].copy()
    y = (rng.random(n) < expit(raw[:n])).astype(int)
    train = x[:n]
    if case == "copies":
        train, y = np.repeat(train, 2, axis=0), np.repeat(y, 2)
    return train, y, x[n:], expit(raw[n:])


def terminal(rule, x):
    """Independent parser for axis-only rules of the historical kernels."""
    k = np.zeros(len(x), dtype=int)
    for _ in range((len(rule) + 1).bit_length()):
        rows = np.flatnonzero(k < len(rule))
        rows = rows[rule[k[rows], 0] >= 0]
        if not len(rows):
            break
        a, u, _, _, code = rule[k[rows]].T
        if not (code == 12).all():
            raise ValueError("Axis controls only")
        k[rows] = 2*k[rows] + 1 + (x[rows, a] > u)
    return k


def risk(logit, prob):
    return float((np.logaddexp(0., logit) - prob * logit).mean())


def _maxdiff(a, b):
    return float(np.abs(a-b).max())


def fixed(model, x, y, q, prob, step):
    """Refit one historical partition with a common second-order loss."""
    rule = model.rules_[step]
    train = terminal(rule, _encode(x, model.thresholds_))
    future = terminal(rule, _encode(q, model.thresholds_))
    nodes, members = np.unique(train, return_inverse=True)
    loc = np.searchsorted(nodes, future)
    np.testing.assert_array_equal(nodes[loc], future)
    # Reconstruct incoming logits by the public storage convention.
    from boostpaths.canopy_paths.kernel import predict
    def before(z):
        return predict(_encode(z, model.thresholds_), model.intercept_,
                       model.rules_[:step], model.values_[:step])

    p = expit(before(x))
    start = before(q)
    g = np.bincount(members, weights=y-p)
    h = np.bincount(members, weights=p*(1.-p))
    rate, reg = model.learning_rate, model.l2
    leaf0, jump0, _, _, _ = solve(nodes, g, h, 0.)
    leaf, jump, via_jump, via_leaf, offdiag = solve(nodes, g, h, reg)
    # The historical Axis model clips; the parameterisation audit above does not.
    native = np.clip(leaf, -5., 5.) if model.mode == "axis" else jump
    native_error = _maxdiff(rate*native, model.values_[step, nodes])
    if step == model.n_estimators_-1:
        np.testing.assert_allclose(start + rate*native[loc], model.decision_function(q),
                                   atol=TOL, rtol=0.)
    errors = dict(orthogonality=offdiag, unpenalised=_maxdiff(leaf0, jump0),
                  matched_leaf=_maxdiff(leaf, via_jump), matched_jump=_maxdiff(jump, via_leaf),
                  native_update=native_error)
    if not all(math.isfinite(v) and v <= TOL for v in errors.values()):
        raise ArithmeticError(errors)
    left = risk(start + rate*leaf[loc], prob)
    right = risk(start + rate*jump[loc], prob)
    return dict(owner=model.mode, step=step+1, leaves=len(nodes),
                axis_would_clip=int((np.abs(leaf) > 5.).sum()), **errors,
                max_weight_gap=_maxdiff(leaf, jump), leaf_loss=left,
                jump_loss=right, delta=right-left)


def audit(case, seed):
    x, y, q, prob = sample(case, seed)
    axis = CanopyBoost(mode="axis", **PARAMS).fit(x, y)
    jump = AnglePath(mode="jump", **PARAMS).fit(x, y)
    if axis.intercept_ != jump.intercept_:
        raise ValueError("Unequal initial logits")
    for a, b in zip(axis.thresholds_, jump.thresholds_, strict=True):
        np.testing.assert_array_equal(a, b)
    key = dict(case=case, seed=seed)
    data = [dict(**key, **fixed(m, x, y, q, prob, i)) for m in (axis, jump)
            for i in (0, m.n_estimators_-1)]
    a, b = axis.decision_function(q), jump.decision_function(q)
    l, r = risk(a, prob), risk(b, prob)
    runs = dict(**key, n_train=len(x), p=x.shape[1], n_query=len(q),
                first_equal=int(np.array_equal(axis.rules_[0], jump.rules_[0])),
                equal_steps=int((axis.rules_ == jump.rules_).all(axis=(1, 2)).sum()),
                axis_splits=int((axis.rules_[:, :, 0] >= 0).sum()),
                jump_splits=int((jump.rules_[:, :, 0] >= 0).sum()),
                axis_loss=l, jump_loss=r, delta=r-l, max_logit_gap=_maxdiff(a, b))
    return runs, data


def aggregate(rows):
    for case in CASES:
        same = [r for r in rows if r["case"] == case]
        delta = np.array([r["delta"] for r in same])
        yield dict(case=case, seeds=len(delta),
                   **{k: np.mean([r[k] for r in same]) for k in
                      ("axis_splits", "jump_splits", "axis_loss", "jump_loss", "delta")},
                   min_delta=delta.min(), max_delta=delta.max(),
                   jump_lower=int((delta < 0.).sum()),
                   first_equal=sum(r["first_equal"] for r in same))


def run():
    runs, partitions = [], []
    with threadpool_limits(limits=1):
        for case in CASES:
            for seed in SEEDS:
                r, f = audit(case, seed)
                runs.append(r)
                partitions.extend(f)
    for case in ("rescale", "future"):
        for ref, row in zip([r for r in runs if r["case"] == "threshold"],
                            [r for r in runs if r["case"] == case], strict=True):
            for k, v in ref.items():
                if k == "case" or (case == "future" and k in ("axis_loss", "jump_loss", "delta")):
                    continue
                if row[k] != v:
                    raise ValueError(("Broken paired invariant", case, k, v, row[k]))
    return {"fixed.csv": partitions, "refit.csv": runs, "summary.csv": list(aggregate(runs))}


def check(path, rows):
    with path.open(encoding="utf-8", newline="") as f:
        archived = list(csv.DictReader(f))
    for left, right in zip(archived, rows, strict=True):
        if left.keys() != right.keys():
            raise ValueError(("Schema changed", path))
        for key, value in right.items():
            same = (left[key] == str(value) if isinstance(value, (str, int)) else
                    math.isclose(float(left[key]), value, abs_tol=TOL, rel_tol=0.))
            if not same:
                raise ValueError(("Different replay", path, key, left[key], value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create synthetic diagnostic tables")
    args = parser.parse_args()
    if args.write:
        DEST.mkdir(exist_ok=True, parents=True)
    for name, rows in run().items():
        if args.write:
            write(DEST/name, rows)
        check(DEST/name, rows)
        print(name, len(rows), "verified")


if __name__ == "__main__":
    main()
