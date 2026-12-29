"""Regularized stacking of the seven existing pair-free columns from 067."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .blend_components import Linear, stumps
from .blendpair import mix
from .decisionpair import baseline
from .signalpair import columns, fit_block

BASES = ("classic", "quarter", "half", "blend")


@dataclass
class Basis:
    origin: float
    block: tuple
    linear: Linear
    simple: object

    @classmethod
    def fit(cls, x, y, seed):
        block = fit_block(x, y, seed, "off")
        return cls(baseline(y), block, Linear.fit(x, y, block[1]), stumps(x, y))

    def matrix(self, x):
        cv = columns(self.block, x, self.origin)
        lin = self.linear.design(x, self.block[1]) @ self.linear.beta
        return np.column_stack((cv[:, :3], lin, self.simple.margin(x) - self.origin))


def classic(y, z):
    """Write BlendPairBoost(off) as a single affine transformation."""
    cv = np.column_stack((z[:, :3], np.zeros((len(z), 2))))
    co, lw, sw, _, rho = mix(y, cv, z[:, 3:6], z[:, 6], "off")
    w = np.r_[co[0] * (1 - rho), co[0] * rho, co[1] / 2, co[1] * lw / 2]
    return np.r_[w * (1 - sw), sw], (1 - sw) * co[-1] + sw * baseline(y)


def grid():
    # Rows are mixtures of Gate128, Gate512, kernel, three ridges and stumps.
    experts = np.array(
        [
            [0.6, 0.1, 0.15, 0.0, 0.15, 0, 0],
            [0.05, 0.55, 0.2, 0, 0.15, 0.05, 0],
            [0.1, 0.1, 0.15, 0, 0.5, 0.15, 0],
            [0, 0.1, 0.05, 0, 0.15, 0.7, 0],
            [0, 0.1, 0.7, 0, 0.2, 0, 0],
            [0.1, 0, 0.05, 0.75, 0.1, 0, 0],
            [0.1, 0.1, 0.05, 0, 0.05, 0, 0.7],
            [0.1, 0.35, 0.15, 0, 0.05, 0, 0.35],
        ]
    )
    masses = np.array([3, 5, 3, 1, 2, 1, 1, 2])
    scale = np.array([0.3, 0.6, 0.9, 1.15, 1.5, 2.0])
    prior = np.array([1, 2, 4, 3, 1, 0.5])
    weights = (scale[:, None, None] * experts[None, :, :]).reshape(-1, 7)
    probs = np.outer(prior, masses).reshape(-1)
    return np.vstack((np.zeros((1, 7)), weights)), np.r_[
        0.08, 0.92 * probs / probs.sum()
    ]


def aggregate(y, z, base):
    if base == "classic":
        return classic(y, z)
    if base == "blend":
        a, b = classic(y, z)
        c, d = aggregate(y, z, "quarter")
        return 0.5 * (a + c), 0.5 * (b + d)
    scale = {"quarter": 0.25, "half": 0.5}[base]
    w, prior = grid()
    origin = baseline(y)
    logits = z @ w.T + origin
    losses = np.sum(np.logaddexp(0.0, logits) - y[:, None] * logits, axis=0)
    return softmax(np.log(prior) - scale * losses) @ w, origin
