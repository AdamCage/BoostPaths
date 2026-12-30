"""One-block, fixed-design log-loss certificate. No fitting and no reuse of labels."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class Certificate:
    index: int
    share: float
    quadratic_lower: float
    gain_lower: float
    gain_upper: float
    oracle_upper: float
    regret_upper: float


def certify(base, changes, y, alpha=0.05):
    """Bound summed expected improvement and regret for a single frozen dictionary.

    Rows of changes are logit differences from base. Inputs other than the
    fresh labels must be fixed before observing y. The null update is allowed.
    """
    base, d, y = (np.asarray(a, dtype=float) for a in (base, changes, y))
    if (base.ndim != 1 or not base.size or y.shape != base.shape or d.ndim != 2 or not len(d)
            or d.shape[1] != len(base) or not np.isfinite(d).all() or not np.isfinite(base).all()
            or not np.isin(y, [0, 1]).all() or not 0 < alpha < 1):
        raise ValueError("Expected finite logits, K by n changes, n binary labels and 0 < alpha < 1")
    q = np.divide(np.tanh(base / 2), 2 * base, out=np.full_like(base, 0.25), where=base != 0)
    v = (d * d) @ q
    c = np.linalg.norm(d, axis=1) * np.sqrt(0.5 * np.log(2 * len(d) / alpha))
    net = d @ (y - expit(base)) - c
    shares = np.clip(np.divide(net, v, out=np.zeros_like(v), where=v > 0), 0.0, 1.0)
    score = shares * (net - 0.5 * shares * v)
    j = int(np.argmax(score))
    a = shares[j]
    initial = np.logaddexp(0, base)

    def gain(delta):
        return (initial - np.logaddexp(0, base + delta) + y * delta).sum(axis=-1)

    chosen = gain(a * d[j])
    # Concave upper functions. Maintain an interval containing each maximum.
    left, right = np.zeros(len(d)), np.ones(len(d))
    for _ in range(45):
        mid = (left + right) / 2
        derivative = (d * (y - expit(base + mid[:, None] * d))).sum(axis=1) + c
        left = np.where(derivative > 0, mid, left)
        right = np.where(derivative > 0, right, mid)
    # A Lipschitz remainder also covers a maximum at either endpoint.
    optimistic = gain(left[:, None] * d) + left * c + (right - left) * (np.abs(d).sum(axis=1) + c)
    upper = float(optimistic.max())
    lower = float(chosen - a * c[j])
    return Certificate(j, float(a), float(score[j]), lower, float(chosen + a * c[j]),
                       upper, max(0.0, upper - lower))
