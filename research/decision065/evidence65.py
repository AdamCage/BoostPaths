"""OOF evidence for changing trust in interaction terms. Development only."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from variation65 import acquire, agreement, baseline, design, pilot, regularize, store


def evidence(a, y, i):
    mat = design(a, 1, 16, i)
    s, rho = agreement(y, mat @ np.array([0.6, 0.2, 0.1, 0.2]))
    si = agreement(y, mat[:, 2])[0]
    sa = agreement(y, mat @ np.array([0.5, 0.2, 0.0, 0.3]))[0]
    return s, rho, si, sa


def generate(y, a, z):
    b = baseline(y)
    for i in [11, 5, 7]:
        s, rho, si, sa = evidence(a, y, i)
        c, t = design(a, rho, 16, i), design(z, rho, 16, i)
        for floor in (1.5, 2.0, 2.5):
            support = np.clip((si - max(floor, sa)) / 2.0, 0.0, 1.0)
            for weight in (0.0, 0.5, 1.0):
                if not weight and floor != 2.0:
                    continue
                alpha = 0.5 + 0.5 * max(
                    support if weight else 0.0, np.clip(s / 6, 0, 1)
                )
                w = regularize(
                    y, c, b, alpha, 8, kw=0.3, aw=0.2, iw=0.1 + weight * support
                )
                yield f"path{i}_floor{floor}_weight{weight}", b + t @ w[:4] + w[-1]


def calculate(j):
    meta, y, yt, cv, final = acquire(j)
    preds = (
        generate(y, cv, final)
        if not meta["fallback"]
        else [("constant", np.full(len(yt), baseline(y)))]
    )
    return [
        {
            **{k: meta[k] for k in ("panel", "task", "repeat", "B")},
            "model": name,
            "loss": np.mean(np.logaddexp(0.0, z) - yt * z),
        }
        for name, z in preds
    ]


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        data = pd.DataFrame(
            [r for result in pool.map(calculate, pilot()) for r in result]
        )
    store(data, "evidence")
