"""Fixed-policy and component controls for 065 on the 064b seed schedule."""

from dataclasses import dataclass

import numpy as np

from boostpaths.autopair import RankSmoother, combine
from boostpaths.pairboost import _data, _integer, _matrix, gate_paths, pair_parts, paths
from boostpaths.prefixpair import agreement, checkpoints, parameters
from boostpaths.symmetric import _folds

POLICIES = {"Fresh": "fresh", "Always": "coverage", "NoPair": "off", "GateBlend": "off"}


@dataclass
class Control:
    n_features_in_: int
    policy_: str
    coef_: np.ndarray
    anchor_: list
    paths_: list
    smoother_: RankSmoother | None
    agreement_: float = 0.0
    rho_: float = 0.0
    fallback_: bool = False

    @property
    def replay_(self):
        return self.policy_ == "coverage"

    def predict_components(self, x):
        x = _matrix(x, self.n_features_in_)
        if self.fallback_:
            return np.zeros((len(x), 4))
        g = checkpoints(self.anchor_, x) @ np.array([1.0 - self.rho_, self.rho_])
        pair = pair_parts(self.paths_, x) if self.paths_ else np.zeros((len(x), 2))
        kernel = (
            self.smoother_.margin(x) if self.smoother_ is not None else np.zeros(len(x))
        )
        return np.column_stack([g, pair, kernel])

    def decision_function(self, x):
        return self.predict_components(x) @ self.coef_[:-1] + self.coef_[-1]


def fit(name, x, y, folds, seed):
    """Fit exactly the components used at inference. No comparison pilot."""
    x, y = _data(x, y, False)
    if name not in POLICIES or not _integer(seed, 0) or len(y) < 9:
        raise ValueError("Invalid control, seed or sample size")
    if min(y.sum(), len(y) - y.sum()) < 3:
        b = np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))
        return Control(
            x.shape[1],
            "off",
            np.array([0.0, 0.0, 0.0, 0.0, b]),
            [],
            [],
            None,
            fallback_=True,
        )

    seed = int(seed)
    policy = POLICIES[name]
    paired, smooth = policy != "off", name != "GateBlend"
    # Preserve 064b column layout and arithmetic for exact fixed-policy parity.
    xx = np.zeros((len(y), 7))
    j = 4 if policy == "coverage" else 2
    for k, (a, v) in enumerate(_folds(x, y, seed, folds)):
        sub = seed + 8192 * k
        data, target = x[a], y[a]
        if np.ptp(target) == 0:
            raise ValueError("Empty training class")
        xx[v, :2] = checkpoints(gate_paths(data, target, sub), x[v])
        if smooth:
            xx[v, 6] = RankSmoother.fit(data, target).margin(x[v])
        if paired:
            xx[v, j : j + 2] = pair_parts(
                paths(data, target, sub, policy, members=2), x[v]
            )
    if not np.isfinite(xx).all():
        raise ValueError("Invalid OOF components")
    if paired:
        s, rho, coef = parameters(xx, y, selected=policy == "coverage")
    else:
        z = 0.8 * xx[:, 1] + 0.2 * xx[:, 6] if smooth else xx[:, 1]
        s, rho = agreement(y, z)
        design = xx[:, [1, 2, 3, 6]].copy()
        design[:, 0] = xx[:, :2] @ np.array([1.0 - rho, rho])
        coef = combine(design, y, paired=False, smooth=smooth)

    anchor = gate_paths(x, y, seed + 24576)
    kernel = RankSmoother.fit(x, y) if smooth else None
    pair = paths(x, y, seed + 24576, policy, members=2) if paired else []
    return Control(x.shape[1], policy, coef, anchor, pair, kernel, s, rho)
