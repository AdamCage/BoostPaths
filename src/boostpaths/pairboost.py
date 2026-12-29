"""063. PairBoost binary classifier with optional Gate anchor and OOF shrinkage."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .direction import _data, _integer, _matrix, calibration_params
from .maxbias import MaxBiasBoost
from .pair_kernel import predict, train
from .symmetric import _folds, _margin

POLICIES = ("coverage", "fresh", "random", "greedy")
MODES = ("PairGate", "Pair", "Joint", "Drop", "Tied", "Fixed")


def schedule(p, rounds, seed, random=False):
    """Cover every unordered pair each ceil(p/2) rounds. Indices of active columns."""
    rng = np.random.default_rng(seed)
    spare = np.full((rounds, 2), -1, dtype=np.int64)
    if p < 2:
        return np.empty((rounds, 0, 2), np.int64), spare
    if random:
        paths = rng.permuted(
            np.broadcast_to(np.arange(p, dtype=np.int64), (rounds, p)), axis=1
        )
    else:
        n = p + p % 2
        k = n // 2
        # 0,-1,+1,-2,+2,...,-k modulo n. Translate by 0,...,k-1.
        offsets = np.empty(n, np.int64)
        offsets[0::2] = np.arange(k)
        offsets[1::2] = -np.arange(1, k + 1)
        cycles = (rounds + k - 1) // k
        labels = rng.permuted(
            np.broadcast_to(np.arange(n, dtype=np.int64), (cycles, n)), axis=1
        )
        t = np.arange(rounds)
        base = (offsets[None, :] + (t % k)[:, None]) % n
        paths = labels[(t // k)[:, None], base]
        if n > p:
            paths = paths[paths != p].reshape(rounds, p)
    edges = np.sort(np.stack([paths[:, :-1], paths[:, 1:]], axis=2), axis=2)
    if p > 2 and rounds > 1:
        # Draw an unordered nonadjacent pair of path positions, without O(p²) storage.
        other = np.random.default_rng([int(rng.integers(1 << 32)), 63307])
        i = other.integers(p - 1, size=rounds - 1)
        j = other.integers(p - 2, size=rounds - 1)
        j += j >= i
        indices = np.arange(1, rounds)
        spare[1:, 0] = paths[indices, np.minimum(i, j)]
        spare[1:, 1] = paths[indices, np.maximum(i, j) + 1]
        spare.sort(axis=1)
    return edges, spare


def boundaries(x, bins):
    """Fit empirical quantile cuts only on the current training matrix."""
    active, cuts = [], []
    for j, col in enumerate(x.T):
        vals, counts = np.unique(col, return_counts=True)
        if len(vals) < 2:
            continue
        if len(vals) <= bins:
            idx = np.arange(len(vals) - 1)
        else:
            ranks = np.cumsum(counts)[:-1]
            goals = np.arange(1, bins) * len(x) / bins
            idx = np.unique(np.abs(ranks[:, None] - goals).argmin(axis=0))
        lo, hi = vals[idx], vals[idx + 1]
        mid = 0.5 * lo + 0.5 * hi
        active.append(j)
        cuts.append(np.where((mid >= lo) & (mid < hi), mid, lo))
    if not active:
        return np.array([0]), (np.empty(0),)
    return np.array(active), tuple(cuts)


def encode(x, active, cuts):
    return np.array(
        [
            np.searchsorted(t, x[:, j], side="left")
            for j, t in zip(active, cuts, strict=True)
        ],
        dtype=np.uint8,
    )


@dataclass
class PairPath:
    active: np.ndarray
    cuts: tuple
    init: float
    splits: np.ndarray
    values: np.ndarray
    trace: np.ndarray

    def predict_parts(self, x):
        return predict(
            encode(x, self.active, self.cuts), self.init, self.splits, self.values
        )

    def columns(self):
        c = self.splits[:, :2]
        return np.where(c < 0, -1, self.active[c])


def paths(x, y, seed, policy="coverage", rounds=128, bins=8, members=3, rate=0.04):
    active, cuts = boundaries(x, bins)
    data = encode(x, active, cuts)
    widths = np.array([len(t) + 1 for t in cuts], dtype=np.int64)
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    out = []
    for m in range(1 if policy == "greedy" else members):
        edges, spare = schedule(
            len(active), rounds, [seed, 63071, m], policy == "random"
        )
        args = (
            data,
            widths,
            y,
            edges,
            spare,
            policy != "fresh",
            policy == "greedy",
            init,
            rate,
        )
        if policy in ("guard", "median"):
            parameters = train(*args, True, None, True, policy == "median")
        elif policy in ("selective", "permuted"):
            parameters = train(*args, True, None)
            if policy == "permuted":
                # Offline control. Derive and permute the mask on this fit only.
                mask = parameters[2][:, 8].astype(np.bool_)
                rng = np.random.default_rng([seed, 63317, m])
                for start in range(1, rounds, 16):
                    rng.shuffle(mask[start : start + 16])
                parameters = train(*args, True, mask)
        else:
            parameters = train(*args)
        out.append(PairPath(active, cuts, init, *parameters))
    return out


def gate_paths(x, y, seed):
    return MaxBiasBoost(mode="gate")._run(x, y, seed)[0]


def pair_parts(fitted, x):
    return sum(path.predict_parts(x) for path in fitted) / len(fitted)


def features(fitted, anchor, x):
    return np.column_stack(
        (_margin(anchor, x) if anchor else np.zeros(len(x)), pair_parts(fitted, x))
    )


def raw_weights(mode):
    # Order: Gate, additive component, interaction, offset.
    return np.array(
        {
            "PairGate": [0.75, 0.25, 0.125, 0.0],
            "Fixed": [0.75, 0.25, 0.25, 0.0],
            "Tied": [0.75, 0.25, 0.25, 0.0],
            "Joint": [0.0, 1.0, 1.0, 0.0],
            "Pair": [0.0, 1.0, 0.25, 0.0],
            "Drop": [0.0, 1.0, 0.0, 0.0],
        }[mode]
    )


def calibrate(x, y, mode):
    """Regularized logistic calibration on out-of-fold predictions only."""
    if mode in ("Joint", "Drop", "Fixed"):
        w = raw_weights(mode)
        a, b = calibration_params(x @ w[:3], y)
        return a * w + np.array([0.0, 0.0, 0.0, b])
    if mode == "Pair":
        # The free coordinates map into [Gate, A, I, intercept].
        transform = np.eye(4)[:, 1:]
        penalty = np.eye(3)
        prior = np.array([1.0, 0.25, 0.0])
    elif mode == "Tied":
        transform = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        penalty = np.eye(3)
        penalty[0, 1] = 1.0
        prior = np.array([1.0, 0.25, 0.0])
    elif mode == "PairGate":
        transform = np.eye(4)
        penalty = np.eye(4)
        penalty[0, 1] = 1.0
        prior = np.array([1.0, 0.25, 0.125, 0.0])
    else:
        raise ValueError("Invalid mode")
    design = np.column_stack([x, np.ones(len(y))]) @ transform

    def objective(w):
        logits = design @ w
        diff = penalty @ w - prior
        loss = (np.logaddexp(0.0, logits) - y * logits).sum() + 4.0 * (diff @ diff)
        return loss, design.T @ (expit(logits) - y) + 8.0 * penalty.T @ diff

    fit = minimize(
        objective,
        np.linalg.solve(penalty, prior),
        jac=True,
        bounds=[(0, None)] * (len(prior) - 1) + [(None, None)],
        options={"maxls": 60, "ftol": 1.0e-14, "gtol": 1.0e-10},
    )
    w = fit.x
    grad = objective(w)[1]
    resid = np.where(
        (w <= 1.0e-12) & (np.arange(len(w)) < len(w) - 1), np.minimum(grad, 0.0), grad
    )
    if np.isfinite(w).all() and np.max(np.abs(resid)) <= 1.0e-5:
        return transform @ w
    # L-BFGS-B can stop on relative function change at a non-stationary
    # point. Solve the same strictly convex problem on at most eight faces.
    for mask in range(1 << (len(w) - 1)):
        free = np.array([j for j in range(len(w)) if not mask & (1 << j)])
        basis = np.eye(len(w))[:, free]

        def equations(v, basis=basis):
            return basis.T @ objective(basis @ v)[1]

        def jacobian(v, basis=basis):
            p = expit(design @ (basis @ v))
            h = (
                design.T @ ((p * (1.0 - p))[:, None] * design)
                + 8.0 * penalty.T @ penalty
            )
            return basis.T @ h @ basis

        point = (
            basis
            @ least_squares(
                equations,
                np.zeros(len(free)),
                jac=jacobian,
                gtol=1.0e-13,
                ftol=1.0e-13,
                xtol=1.0e-13,
            ).x
        )
        grad = objective(point)[1]
        if (
            min(point[:-1]) >= 0.0
            and np.max(np.abs(grad[free])) < 1.0e-8
            and grad.min() >= -1.0e-8
        ):
            return transform @ point
    raise RuntimeError("PairBoost calibration failed first-order conditions")


def oof(
    x,
    y,
    folds,
    seed,
    policy="coverage",
    rounds=128,
    bins=8,
    members=3,
    rate=0.04,
    anchor=True,
):
    out = np.full((len(y), 3), np.nan)
    for k, (a, v) in enumerate(_folds(x, y, seed, folds)):
        if np.ptp(y[a]) == 0:
            raise ValueError("Empty training class")
        sub = seed + 8192 * k
        pair = paths(x[a], y[a], sub, policy, rounds, bins, members, rate)
        gate = gate_paths(x[a], y[a], sub) if anchor else None
        out[v] = features(pair, gate, x[v])
    return out


class PairBoost(ClassifierMixin, BaseEstimator):
    """Binary log-loss classifier on finite numeric features.

    PairGate fits a 3-path Gate anchor and 3 joint paths by default.
    Pair fits only the joint paths. Coefficients multiply Gate, A, I and 1.
    The interaction is orthogonal to the additive terms in each tree's
    regularized training Hessian, not in an unknown population distribution.
    """

    def __init__(
        self,
        *,
        mode="PairGate",
        policy="coverage",
        rounds=128,
        bins=8,
        members=3,
        rate=0.04,
        seed=0,
    ):
        self.mode = mode
        self.policy = policy
        self.rounds = rounds
        self.bins = bins
        self.members = members
        self.rate = rate
        self.seed = seed

    def fit(self, x, y, *, folds=None):
        x, y = _data(x, y, False)
        if not (
            self.mode in MODES
            and self.policy in (*POLICIES, "selective", "permuted", "guard", "median")
            and _integer(self.rounds, 1)
            and _integer(self.members, 1)
            and _integer(self.bins, 2)
            and self.bins <= 64
            and _integer(self.seed, 0)
            and isinstance(self.rate, (float, int))
            and 0 < self.rate <= 1
        ):
            raise ValueError("Invalid PairBoost setting")
        if len(y) < 9:
            raise ValueError("Need at least nine rows")
        seed = int(self.seed)
        anchor = self.mode in ("PairGate", "Fixed", "Tied")
        self.classes_ = np.arange(2)
        self.n_features_in_ = x.shape[1]
        self.fallback_ = bool(min(y.sum(), len(y) - y.sum()) < 3)
        self.raw_coef_ = raw_weights(self.mode)
        self.constant_logit_ = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
        if self.fallback_:
            self.paths_, self.anchor_ = [], []
            self.coef_ = np.array([0.0, 0.0, 0.0, self.constant_logit_])
            self.raw_coef_ = self.coef_.copy()
            return self
        args = (self.policy, self.rounds, self.bins, self.members, self.rate)
        self.coef_ = calibrate(oof(x, y, folds, seed, *args, anchor), y, self.mode)
        self.paths_ = paths(x, y, seed + 24576, *args)
        self.anchor_ = gate_paths(x, y, seed + 24576) if anchor else []
        return self

    def predict_components(self, x):
        check_is_fitted(self, ["paths_", "coef_"])
        x = _matrix(x, self.n_features_in_)
        if self.fallback_:
            return np.zeros((len(x), 3))
        return features(self.paths_, self.anchor_, x)

    def raw_margin(self, x):
        return self.predict_components(x) @ self.raw_coef_[:3] + self.raw_coef_[3]

    def decision_function(self, x):
        return self.predict_components(x) @ self.coef_[:3] + self.coef_[3]

    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return np.column_stack([1.0 - p, p])

    def predict(self, x):
        return (self.decision_function(x) > 0.0).astype(int)
