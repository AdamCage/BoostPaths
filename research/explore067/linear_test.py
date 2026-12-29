"""Verify fitted logistic gradients, transformations and reuse."""

import numpy as np
from linear import SCALES, baseline, fit
from linear_guard import WeightedRanks, reuse
from scipy.special import expit
from threadpoolctl import threadpool_limits


def verify():
    rng = np.random.default_rng(676701)
    for n in (64, 128):
        for p in (1, 9, 128):
            for mode in ("constant", "ties", "continuous"):
                x = rng.normal(size=(n, p))
                if mode == "constant":
                    x.fill(2.0)
                if mode == "ties":
                    x = np.round(x)
                y = rng.integers(0, 2, size=n).astype(float)
                test = rng.normal(size=(33, p))
                sub, beta = fit(x, y)
                a = sub.design(x)
                for k, s in enumerate(SCALES):
                    reg = np.r_[beta[:-1, k] / s**2, beta[-1, k]]
                    grad = a.T @ (expit(baseline(y) + a @ beta[:, k]) - y) + reg
                    assert np.max(np.abs(grad)) < 1.0e-8
                full = sub.design(test) @ beta
                twin = reuse(x, y, WeightedRanks.fit(x, y))(test)
                np.testing.assert_allclose(full, twin, rtol=0.0, atol=1.0e-8)
                sym, opposite = fit(x[::-1], 1.0 - y[::-1])
                np.testing.assert_allclose(
                    sym.design(test) @ opposite, -full, rtol=0.0, atol=1.0e-8
                )
    print("18 linear fits, gradients, shared ranks and label reversal verified")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()
