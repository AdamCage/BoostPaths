"""Binary boosting with independent, bounded grammar search in every parent."""

from dataclasses import asdict, dataclass
import json
from numbers import Integral
from pathlib import Path

import numpy as np
from numba import njit
from scipy.special import expit
from .grammar import ARITY, Expression, counts, scalar, tolerances
from .search import choose


MODES = (
    "axis-local",
    "ratio-local",
    "local-2",
    "local-3",
    "local-4",
    "shared-pool",
    "global-FE",
    "scaled-fee",
)


def _matrix(X, width=None):
    X = np.asarray(X, dtype=np.float64, order="C")
    if X.ndim != 2 or not min(X.shape) or width is not None and X.shape[1] != width:
        raise ValueError("Expected a nonempty numeric matrix of the fitted width")
    return X


def _labels(y, n):
    y = np.asarray(y, dtype=float)
    if y.shape != (n,) or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("Expected one 0/1 target per row")
    return y


def quotas(available, budget):
    # Cycle 2,3,4,2 and redistribute unused places in small grammars.
    used = [0] * 3
    if budget and budget < sum(x > 0 for x in available):
        raise ValueError("Budget cannot cover all orders")
    while sum(used) < min(budget, sum(available)):
        for j in (0, 1, 2, 0):
            if used[j] < available[j] and sum(used) < budget:
                used[j] += 1
    return tuple(used)


@njit(cache=True)
def apply(X, raw, tol, positive, trees, roots, rate, start):
    out = np.full(len(X), start)
    reads = 0
    for i in range(len(X)):
        for offset in roots:
            j = offset
            step = trees[j, 15]
            while trees[j, 0] >= 0:
                node = trees[j]
                key = (
                    int(node[0]),
                    int(node[1]),
                    int(node[2]),
                    int(node[3]),
                    int(node[4]),
                )
                val = scalar(key, X[i], raw[i], tol, positive)
                reads += ARITY[key[0]]
                right = int(val > node[5]) if np.isfinite(val) else int(node[6])
                step += rate * (right - node[7]) * node[8]
                j = offset + int(node[9 + right])
            out[i] += step
    return out, reads


@dataclass
class ExpressionBoost:
    """Raw arithmetic inputs and axis inputs may differ but must share row order.

    fit(X, y, raw=R, eligible=mask, eval_set=(Xv, yv, Rv)) uses X for axes
    and R for arithmetic. Omit raw and Rv when X already contains original
    units. When separate raw data are given, prediction also requires raw.
    A frozen dictionary is a sequence of Expression instances without cuts.
    """

    mode: str = "local-4"
    n_estimators: int = 1536
    max_depth: int = 8
    learning_rate: float = 0.05
    min_leaf: int = 8
    l2: float = 6.0
    max_bins: int = 128
    patience: int = 50
    budget: int = 48
    screen: int = 96
    finalists: int = 8
    penalty: float = 0.55
    relative: float = 1.0e-12
    positive: bool = False
    seed: int = 42
    log_candidates: bool = False

    def _check(self):
        for v in (
            self.n_estimators,
            self.max_depth,
            self.min_leaf,
            self.max_bins,
            self.patience,
            self.budget + 1,
            self.screen,
            self.finalists,
            self.seed + 1,
        ):
            if not isinstance(v, Integral) or isinstance(v, bool) or v < 1:
                raise ValueError("Invalid integer parameter")
        if (
            self.mode not in MODES
            or self.max_depth > 24
            or min(self.screen, self.max_bins) < 2
        ):
            raise ValueError("Invalid mode, depth, screen or bins")
        if (
            not 0 < self.learning_rate <= 1
            or not 0 < self.l2 < np.inf
            or not 0 <= self.penalty < np.inf
            or not 0 <= self.relative < 1
        ):
            raise ValueError("Invalid rate, regularization or numerical tolerance")

    def _inputs(self, X, raw):
        X = _matrix(X, self.n_features_in_)
        if self.separate_ != (raw is not None):
            raise ValueError("Use the same raw input convention as in fit")
        raw = X if raw is None else _matrix(raw, self.n_raw_)
        if len(X) != len(raw):
            raise ValueError("Mismatching row count")
        return X, raw

    def fit(
        self,
        X,
        y,
        *,
        raw=None,
        eligible=None,
        eval_set=None,
        dictionary=None,
        force_root=None,
    ):
        self._check()
        self.separate_ = raw is not None
        self.n_features_in_ = _matrix(X).shape[1]
        self.n_raw_ = _matrix(raw).shape[1] if self.separate_ else self.n_features_in_
        X, raw = self._inputs(X, raw)
        n = len(X)
        y = _labels(y, n)
        if not 0 < y.sum() < n:
            raise ValueError("Both classes required")
        if force_root is not None and (
            not 0 <= force_root < X.shape[1]
            or not np.isin(X[:, force_root], [0.0, 1.0]).all()
        ):
            raise ValueError("Expected a binary diagnostic root")
        if eval_set is not None:
            v, z, *rv = eval_set
            v, rv = self._inputs(v, *rv) if rv else self._inputs(v, None)
            z = _labels(z, len(v))
        mask = np.ones(self.n_raw_, bool) if eligible is None else np.asarray(eligible)
        if mask.shape != (self.n_raw_,) or mask.dtype != bool:
            raise ValueError("Expected a Boolean arithmetic mask")
        fields = np.flatnonzero(mask)
        ratio = self.mode == "ratio-local"
        order = {"axis-local": 1, "ratio-local": 2, "local-2": 2, "local-3": 3}.get(
            self.mode, 4
        )
        self.available_ = counts(len(fields), order, ratio)
        self.limits_ = quotas(self.available_, self.budget)
        frozen = self.mode == "global-FE"
        if frozen != (dictionary is not None):
            raise ValueError("Supply a dictionary only for global-FE")
        keys = set()
        if frozen:
            for expr in dictionary:
                if expr.op == "axis" or any(
                    j >= len(mask) or not mask[j] for j in expr.indices
                ):
                    raise ValueError("Invalid frozen expression")
                keys.add(expr.key)
        fixed = np.array(sorted(keys), dtype=np.int64).reshape(-1, 5)
        self.tol_ = tolerances(raw, self.relative)
        rng = np.random.default_rng(self.seed)
        start = self.intercept_ = float(np.log(y.mean() / (1.0 - y.mean())))
        f = np.full(n, start)
        if eval_set is not None:
            valid = np.full(len(v), start)
        gamma = 0.05 / np.sqrt(n)
        self.classes_ = np.arange(2)
        self.logs_, trees, curve = [], [], []
        best, keep = np.inf, self.n_estimators
        for t in range(self.n_estimators):
            p = expit(f)
            g, h = y - p - gamma * (f - start), p * (1.0 - p) + gamma
            shift = float(self.learning_rate * g.sum() / (h.sum() + self.l2))
            nodes = []
            pool = fixed
            logs = {}

            # Flat tree rows: key(5), cut, missing right, q, b, left, right,
            # n, best axis, Q, charge, root shift. Children use local offsets.
            def grow(rows, depth, step):
                nonlocal pool
                j = len(nodes)
                node = [-1] * 11 + [len(rows), 0.0, 0.0, 0.0, shift if j == 0 else 0.0]
                nodes.append(node)
                if len(rows) >= 2 * self.min_leaf and depth < self.max_depth:
                    generate = (
                        not frozen
                        and sum(self.limits_) > 0
                        and (self.mode != "shared-pool" or j == 0)
                    )
                    force = int(force_root) if j == 0 and force_root is not None else -1
                    key, test, axis, cost, candidates, count, right = choose(
                        X,
                        raw,
                        rows,
                        g[rows],
                        h[rows],
                        self.tol_,
                        bool(self.positive),
                        fields,
                        self.limits_,
                        ratio,
                        int(self.screen),
                        int(self.min_leaf),
                        float(self.l2),
                        int(self.max_bins),
                        int(self.finalists),
                        int(rng.integers(2**31)),
                        int(self.budget),
                        float(self.penalty),
                        self.mode == "scaled-fee",
                        pool,
                        generate,
                        force,
                    )
                    if self.mode == "shared-pool" and not j:
                        pool = candidates[:count].copy()
                    if self.log_candidates:
                        logs[j] = (candidates, count)
                    if key[1] >= 0:
                        gain, cut, mr, q, b = test
                        node[:9] = [*key, cut, mr, q, b]
                        node[12:15] = [axis, gain, cost]
                        for side, part in enumerate((~right, right)):
                            if part.sum() < self.min_leaf:
                                raise ArithmeticError(
                                    "Routing disagrees with prefix search"
                                )
                            node[9 + side] = grow(
                                rows[part],
                                depth + 1,
                                step + self.learning_rate * (side - q) * b,
                            )
                        return j
                f[rows] += step
                return j

            grow(rng.permutation(n), 0, shift)
            tree = np.asarray(nodes, dtype=float)
            trees.append(tree)
            self.logs_.append(logs)
            if eval_set is not None:
                valid += apply(
                    v,
                    rv,
                    self.tol_,
                    self.positive,
                    tree,
                    np.array([0]),
                    float(self.learning_rate),
                    0.0,
                )[0]
                loss = float(np.mean(np.logaddexp(0.0, valid) - z * valid))
                curve.append(loss)
                if loss < best:
                    best, keep = loss, t + 1
                if t + 1 - keep >= self.patience:
                    break
        self.attempted, self.best_iteration = len(trees), int(keep)
        self.validation_curve_ = np.array(curve)
        self.trees_ = np.vstack(trees[:keep])
        self.roots_ = np.cumsum(
            [0] + [len(a) for a in trees[: keep - 1]], dtype=np.int64
        )
        return self

    def _predict(self, X, raw):
        X, raw = self._inputs(X, raw)
        return apply(
            X,
            raw,
            self.tol_,
            self.positive,
            self.trees_,
            self.roots_,
            float(self.learning_rate),
            self.intercept_,
        )

    def decision_function(self, X, *, raw=None):
        return self._predict(X, raw)[0]

    def predict_proba(self, X, *, raw=None):
        p = expit(self.decision_function(X, raw=raw))
        return np.column_stack((1.0 - p, p))

    def nodes(self):
        """Yield retained tree index, local node index, path and compact node."""
        for t, offset in enumerate(self.roots_):
            stack = [(0, "")]
            while stack:
                j, path = stack.pop()
                node = self.trees_[offset + j]
                yield t, j, path, node
                if node[0] >= 0:
                    stack.extend(
                        [(int(node[10]), path + "R"), (int(node[9]), path + "L")]
                    )

    def stats(self, X, *, raw=None):
        return dict(
            bytes=len(self.dumps().encode()),
            depth=max(len(r[2]) for r in self.nodes()),
            reads=self._predict(X, raw)[1] / len(X),
        )

    def export_rules(self):
        lines = [
            f"F0 = {self.intercept_!r}, rate = {self.learning_rate!r}",
            f"positive_denominator = {self.positive}, eps = {self.tol_.tolist()}",
            "Division requires abs(den) > sum(eps of denominator fields).",
            "axis uses X, arithmetic uses raw. Nonfinite results use missing.",
        ]
        for t, j, path, a in self.nodes():
            if not j:
                lines.append(f"tree {t}, shift {float(a[15])!r}")
            if a[0] < 0:
                lines.append(f"{j} {path} stop")
            else:
                lines.append(
                    f"{j} {path} {Expression.from_key(a)} > {a[5]} "
                    f"missing={'R' if a[6] else 'L'} L={int(a[9])} R={int(a[10])} "
                    f"add rate * (right - {a[7]}) * {a[8]}"
                )
        return "\n".join(lines)

    def dumps(self):
        return json.dumps(
            dict(
                version=1,
                params=asdict(self),
                width=self.n_features_in_,
                raw=self.n_raw_,
                separate=self.separate_,
                tol=self.tol_.tolist(),
                start=self.intercept_,
                trees=self.trees_.tolist(),
                roots=self.roots_.tolist(),
                attempted=self.attempted,
            ),
            allow_nan=False,
            separators=(",", ":"),
        )

    def save(self, path):
        Path(path).write_text(self.dumps(), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d["version"] != 1:
            raise ValueError("Unknown format")
        m = cls(**d["params"])
        m._check()
        m.n_features_in_, m.n_raw_, m.separate_ = d["width"], d["raw"], d["separate"]
        m.tol_, m.intercept_ = np.asarray(d["tol"], float), float(d["start"])
        m.roots_, m.trees_ = np.array(d["roots"], np.int64), np.array(d["trees"], float)
        m.classes_ = np.arange(2)
        m.best_iteration, m.attempted = len(m.roots_), d["attempted"]
        if (
            not len(m.roots_)
            or m.roots_[0] != 0
            or np.any(np.diff(m.roots_) <= 0)
            or m.tol_.shape != (m.n_raw_,)
            or not np.isfinite(m.tol_).all()
            or not np.isfinite(m.intercept_)
            or m.trees_.ndim != 2
            or m.trees_.shape[1] != 16
            or not np.isfinite(m.trees_).all()
        ):
            raise ValueError("Corrupt model")
        for root, end in zip(m.roots_, [*m.roots_[1:], len(m.trees_)]):
            if not root < end <= len(m.trees_):
                raise ValueError("Invalid tree offset")
            for j, a in enumerate(m.trees_[root:end]):
                if a[0] == -1:
                    continue
                if not 0 <= a[0] < len(ARITY) or a[6] not in (0, 1):
                    raise ValueError("Invalid operator or missing route")
                expr = Expression.from_key(a)
                if (
                    max(expr.indices) >= (m.n_features_in_ if a[0] == 0 else m.n_raw_)
                    or tuple(a[:5]) != expr.key
                    or not j < int(a[9]) < int(a[10]) < end - root
                ):
                    raise ValueError("Invalid operand or child offset")
        return m
