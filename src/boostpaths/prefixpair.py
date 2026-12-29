"""064b. Use held-out agreement to regulate the depth of the Gate trajectory."""

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .autopair import AutoPairBoost, RankSmoother, combine, replay_decision
from .pairboost import _data, _integer, _matrix, gate_paths, pair_parts, paths
from .symmetric import _folds


def agreement(y, z):
    p = y.mean()
    c = z - z.mean()
    s = float((c @ (y - p)) / np.sqrt(max(p * (1.0 - p) * (c @ c), 1.0e-14)))
    return s, float(np.clip(s / 4.0, 0.0, 1.0))


def checkpoints(ensemble, x):
    return sum(a.margins(x, (64, 512)) for a in ensemble) / len(ensemble)


def pilots(x, y, folds, seed):
    xx = np.zeros((len(y), 7))
    for k, (a, v) in enumerate(_folds(x, y, seed, folds)):
        sub = seed + 8192 * k
        data, target = x[a], y[a]
        if np.ptp(target) == 0:
            raise ValueError("Empty training class")
        xx[v, :2] = checkpoints(gate_paths(data, target, sub), x[v])
        xx[v, 6] = RankSmoother.fit(data, target).margin(x[v])
        for j, policy in ((2, "fresh"), (4, "coverage")):
            xx[v, j : j + 2] = pair_parts(
                paths(data, target, sub, policy, members=2), x[v]
            )
    if not np.isfinite(xx).all():
        raise ValueError("Invalid OOF components")
    return xx


def parameters(xx, y, selected, prefix=True):
    design = xx[:, [1, 4, 5, 6] if selected else [1, 2, 3, 6]].copy()
    s, rho = agreement(y, design @ np.array([0.6, 0.2, 0.1, 0.2]))
    if not prefix:
        rho = 1.0
    design[:, 0] = xx[:, :2] @ np.array([1.0 - rho, rho])
    return s, rho, combine(design, y)


class PrefixPairBoost(AutoPairBoost):
    """Fixed 064b estimator. Use policy='auto' for the data-driven choice."""

    def __init__(self, *, seed=0, policy="auto"):
        super().__init__(seed=seed, policy=policy)

    def fit(self, x, y, *, folds=None):
        x, y = _data(x, y, False)
        if not (
            _integer(self.seed, 0)
            and self.policy in ("auto", "fresh", "coverage")
            and len(y) >= 9
        ):
            raise ValueError("Invalid PrefixPairBoost settings or sample size")
        self.rho_, self.agreement_ = 0.0, 0.0
        if min(y.sum(), len(y) - y.sum()) < 3:
            return super().fit(x, y, folds=folds)
        self.n_features_in_ = x.shape[1]
        self.classes_ = np.arange(2)
        self.constant_logit_ = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
        self.fallback_ = False
        seed = int(self.seed)
        cv = pilots(x, y, folds, seed)
        self.gain_, self.spread_, decision = replay_decision(
            y, cv[:, 2] + cv[:, 3], cv[:, 4] + cv[:, 5]
        )
        self.replay_ = decision if self.policy == "auto" else self.policy == "coverage"
        self.policy_ = "coverage" if self.replay_ else "fresh"
        self.agreement_, self.rho_, self.coef_ = parameters(cv, y, self.replay_)
        self.raw_coef_ = np.array([0.6, 0.2, 0.1, 0.2, 0.0])
        self.anchor_ = gate_paths(x, y, seed + 24576)
        self.smoother_ = RankSmoother.fit(x, y)
        self.paths_ = paths(x, y, seed + 24576, self.policy_, members=2)
        return self

    def predict_components(self, x):
        check_is_fitted(self, ["paths_", "coef_"])
        x = _matrix(x, self.n_features_in_)
        if self.fallback_:
            return np.zeros((len(x), 4))
        g = checkpoints(self.anchor_, x) @ np.array([1.0 - self.rho_, self.rho_])
        return np.column_stack(
            [g, pair_parts(self.paths_, x), self.smoother_.margin(x)]
        )
