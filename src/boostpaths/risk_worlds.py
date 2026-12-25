"""056. Nested training samples, paired dimensions and conditional test risks."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, xlogy

WORLDS = ("null", "linear", "interaction", "additive", "rare", "proxy")
SIZES = (128, 512, 2048)
DIMS = (10, 100)
REPS = 64
TEST = 16384
STEPS = (5, 20, 40, 80)


@dataclass(frozen=True)
class Sample:
    x: np.ndarray
    y: np.ndarray
    query: np.ndarray
    prob: np.ndarray
    drift: np.ndarray | None


def truth(x, world):
    a, b, c = x[:, :3].T
    if world == "null":
        return np.full(len(x), 0.5)
    if world == "linear":
        return expit(1.2 * a - 0.9 * b + 0.6 * c)
    if world == "interaction":
        return expit(1.8 * np.sign(a) * np.sign(b) + 0.7 * np.sign(c))
    if world == "additive":
        return expit(
            1.35 * np.sin(1.6 * a) + 0.9 * np.tanh(2 * b) + 0.65 * (np.minimum(c * c, 6.0) - 1.0)
        )
    if world == "rare":
        return 0.01 + 0.40 * (a > 1.2815515655446004)
    if world == "proxy":
        return expit(1.5 * np.sign(a) + 0.7 * np.sign(b))
    raise ValueError(world)


def draw(world, rep, *, series=0):
    """Samples for both dimensions. Axis labels are never fed to an estimator."""
    w = WORLDS.index(world)
    if not 0 <= rep < REPS or series < 0:
        raise ValueError("Invalid history")
    rng = np.random.default_rng(56_000_000 + 10000 * series + 100 * w + rep)
    full = rng.normal(size=(max(SIZES) + TEST, max(DIMS)))
    probs = truth(full, world)
    y = (rng.random(max(SIZES)) < probs[: max(SIZES)]).astype(np.int32)
    drift = None
    if world == "proxy":
        # At test only, the eight proxies can lose their relation to the signal.
        drift = full[max(SIZES) :].copy()
        full[:, 2:10] = 0.97 * full[:, :1] + np.sqrt(1.0 - 0.97**2) * full[:, 2:10]
    return Sample(full[: max(SIZES)], y, full[max(SIZES) :], probs[max(SIZES) :], drift)


def expected(prob, z):
    return float((np.logaddexp(0.0, z) - prob * z).mean())


def entropy(prob):
    return float((-xlogy(prob, prob) - xlogy(1.0 - prob, 1.0 - prob)).mean())


def measures(prob, z):
    if z.shape != prob.shape or not np.isfinite(z).all():
        raise ValueError("Invalid test margins")
    pred = expit(z)
    loss = expected(prob, z)
    return dict(
        loss=loss,
        excess=loss - entropy(prob),
        excess_brier=float(np.square(prob - pred).mean()),
        mean_prediction=float(pred.mean()),
        constant=int(np.ptp(z) == 0.0),
    )
