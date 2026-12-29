"""Second-pass oblique cuts and product splits on pairs selected by boosting."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .autopair import _ranks
from .blend_components import stumps
from .decisionpair import baseline
from .pair_screen import representatives
from .pairboost import paths

RULES = ("plain", "soft", "strict", "odds", "force", "off")


def nominate(x, y, seed):
    """Mix the rankings by accumulated interaction energy and joint gain."""
    keep = representatives(x)
    if len(keep) < 2:
        return ()
    energy, gain = {}, {}
    for model in paths(x[:, keep], y, seed, "fresh", members=2):
        for t in np.flatnonzero(model.splits[:, 1] >= 0):
            a, b = model.splits[t, :2]
            key = tuple(sorted(int(j) for j in keep[model.active[[a, b]]]))
            energy[key] = energy.get(key, 0.0) + model.trace[t, 6] ** 2
            gain[key] = gain.get(key, 0.0) + max(0.0, model.trace[t, 0])
    ordered = [sorted(d, key=lambda k: (-d[k], k)) for d in (energy, gain)]
    return tuple(dict.fromkeys(k for row in zip(*ordered, strict=True) for k in row))[
        :8
    ]


@dataclass
class Projections:
    columns: list
    scale: np.ndarray
    shift: np.ndarray
    inv: np.ndarray
    pairs: tuple
    indices: np.ndarray
    model: object = None

    @classmethod
    def fit(cls, x, y, pairs):
        if not pairs:
            return None
        active, ij = np.unique(np.array(pairs), return_inverse=True)
        a = x[:, active]
        scale = np.maximum(1e-100, np.max(np.abs(a), axis=0))
        v = a / scale
        columns = [(int(k), np.sort(x[:, k])) for k in active]
        out = cls(
            columns,
            scale,
            v.mean(axis=0),
            1 / np.maximum(v.std(axis=0), 1e-12),
            pairs,
            ij.reshape(-1, 2),
        )
        out.model = stumps(out.transform(x), y)
        return out

    def transform(self, x):
        with np.errstate(over="ignore"):
            raw = x[:, [k for k, _ in self.columns]] / self.scale
            a = np.clip((raw - self.shift) * self.inv, -3.0, 3.0)
        z = 0.5 * (a + np.sqrt(3.0) * _ranks(self.columns, x))
        u, v = z[:, self.indices[:, 0]], z[:, self.indices[:, 1]]
        return np.column_stack(
            (u + v, u - v, 2 * u + v, 2 * u - v, u + 2 * v, u - 2 * v, u * v)
        )

    def margin(self, x):
        return self.model.margin(self.transform(x))


def review(x, y, test, seed):
    pairs = nominate(x, y, seed)
    model = Projections.fit(x, y, pairs)
    if model is None:
        return np.zeros(len(test)), ()
    return model.margin(test) - baseline(y), pairs


@dataclass(frozen=True)
class Vote:
    score: float
    radius: float
    odds_weight: float

    def weight(self, rule):
        if rule == "off":
            return 0.0
        if rule == "force":
            return 1.0
        if rule == "odds":
            return self.odds_weight
        q = {"plain": 0.0, "soft": 0.5, "strict": 1.0}[rule]
        return float(
            np.clip((self.score - q * np.sqrt(self.radius)) / (self.radius + 4), 0, 1)
        )


def assess(y, base, pair):
    """Compare two complete logits using training labels only."""
    delta = pair - base
    radius = 0.25 * (delta @ delta)
    score = delta @ (y - expit(base))
    if radius == 0.0:
        return Vote(0.0, 0.0, 0.0)
    grid = np.arange(1, 5) * 0.25
    z = base[:, None] + delta[:, None] * grid
    loss = np.sum(np.logaddexp(0, z) - z * y[:, None], axis=0)
    start = np.sum(np.logaddexp(0, base) - base * y)
    gains = start - loss
    # Excess mixture likelihood above equal odds against no second pass.
    ratio = np.exp(np.clip(gains, -600, 600))
    mean = float(ratio.mean())
    odds_weight = max(0, 1 - 1 / mean) * float(grid @ ratio / ratio.sum())
    return Vote(float(score), float(radius), odds_weight)
