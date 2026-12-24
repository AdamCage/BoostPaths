"""Синтетические выборки с известной вероятностью события. См. research/worlds.md."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

WORLDS = ("linear", "interaction", "credit")


@dataclass(frozen=True)
class Sample:
    """В модель передаётся только X. Суммы в миллионах, y=None для сценариев."""

    X: np.ndarray
    y: np.ndarray | None
    p: np.ndarray
    amount: np.ndarray | None = None
    revenue: np.ndarray | None = None
    debt: np.ndarray | None = None


def _probability(world: str, X: np.ndarray) -> np.ndarray:
    a, b, c, d, e, f = X[:, :6].T
    if world == "linear":
        logit = -1.7 + 0.9 * a - 0.7 * b + 0.45 * c - 0.25 * d
    elif world == "interaction":
        logit = (-1.65 + 1.15 * np.sign(a * b) + 0.9 * np.sin(c)
                 + 0.7 * d * (e > 0) + 0.4 * f)
    elif world == "credit":
        # a = A/R, b = (D+A)/R. Более низкая маржа усиливает эффект суммы.
        logit = (-2.4 + (1.6 + 4 * np.maximum(0.1 - d, 0)) * a + 0.95 * b
                 - 3.5 * (d - 0.1) - 0.65 * (e - 1.6) - 0.7 * (f - 0.4))
    else:
        raise ValueError(f"Unknown world: {world}")
    return 1 / (1 + np.exp(-logit))


def _ratios(X, amount, revenue, debt):
    X[:, 0] = amount / revenue
    X[:, 1] = (debt + amount) / revenue


def generate(world: str, n: int, seed: int, *, segment: str = "standard",
             n_high: int = 0) -> Sample:
    """Для независимых выборок указывайте разные seed.

    В credit при одном seed и разном n_high сохраняются компании, порядок
    расширения области и случайные числа для генерации бинарного исхода.
    """
    if world not in WORLDS:
        raise ValueError(f"Unknown world: {world}")
    for name, value in (("n", n), ("seed", seed), ("n_high", n_high)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if n < 1 or n_high > n:
        raise ValueError("Require n >= 1 and 0 <= n_high <= n")
    if segment not in ("standard", "high") or (segment == "high" and n_high):
        raise ValueError("Use segment='standard' with n_high or segment='high' alone")
    if world != "credit" and (segment != "standard" or n_high):
        raise ValueError("Only credit supports high requests")

    features, sizes, order, labels = map(
        np.random.default_rng, np.random.SeedSequence(seed).spawn(4)
    )
    amount = revenue = debt = None
    if world == "credit":
        revenue = np.exp(features.uniform(np.log(40), np.log(400), n))
        X = np.empty((n, 10))
        X[:, 2] = features.uniform(0.02, 0.65, n)
        debt = X[:, 2] * revenue
        X[:, 3] = features.uniform(-0.1, 0.3, n)
        X[:, 4] = features.uniform(0.4, 2.8, n)
        X[:, 5] = features.uniform(0.1, 0.7, n)
        X[:, 6:] = features.random((n, 4))

        u = sizes.random(n)
        amount = 25 - 24 * u
        count = n if segment == "high" else n_high
        high = order.permutation(n)[:count]
        amount[high] = 50 - 25 * u[high]
        _ratios(X, amount, revenue, debt)
    else:
        X = features.standard_normal((n, 10))
    p = _probability(world, X)
    y = (labels.random(n) < p).astype(np.int8)
    return Sample(X, y, p, amount, revenue, debt)


def scenario(sample: Sample, amount: float) -> Sample:
    """Для тех же компаний пересчитать запрос A в диапазоне от 1 до 50 млн."""
    if sample.revenue is None or sample.debt is None:
        raise ValueError("A scenario requires a credit sample")
    if isinstance(amount, bool) or not isinstance(amount, Real) or not 1 <= amount <= 50:
        raise ValueError("Expected one amount in [1, 50] million")
    amounts = np.full(len(sample.X), amount, dtype=float)
    X = sample.X.copy()
    _ratios(X, amounts, sample.revenue, sample.debt)
    return Sample(X, None, _probability("credit", X), amounts,
                  sample.revenue.copy(), sample.debt.copy())
