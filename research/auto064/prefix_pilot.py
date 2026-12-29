"""Evaluate alternate Gate checkpoints on the fixed 42 development tasks."""

import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from inputs64 import HERE, pilot, ss
from pilot_compare import select
from scipy.optimize import minimize
from scipy.special import expit
from shrink_pilot import confidence

from boostpaths.autopair import combine
from boostpaths.pairboost import gate_paths


def prefix(x, y, test, seed):
    return sum(a.margins(test, (64, 128, 256, 512)) for a in gate_paths(x, y, seed)) / 3


def optional(z, y, prior, strength):
    mat = np.column_stack([z, np.ones(len(y))])
    penalty = np.eye(6)
    penalty[0] = [1, 1, 1, 0, 1, 0]
    penalty[1] = [prior - 1, prior, 0, 0, 0, 0]
    target = np.array([1.0, 0.0, 0.2, 0.1, 0.2, 0.0])
    penalty[0] *= np.sqrt(strength / 8)
    target[0] *= np.sqrt(strength / 8)

    def cost(w):
        logits = mat @ w
        diff = penalty @ w - target
        return (np.logaddexp(0.0, logits) - y * logits).sum() + 8 * (
            diff @ diff
        ), mat.T @ (expit(logits) - y) + 16 * penalty.T @ diff

    return minimize(
        cost,
        np.linalg.solve(penalty, target),
        jac=True,
        bounds=[(0, None)] * 5 + [(None, None)],
        options={"ftol": 1.0e-14, "gtol": 1.0e-9, "maxls": 60},
    ).x


def job(item):
    j, r = item
    meta, x, y, test, yt, folds, seed = ss.real(j)
    assert meta == r[0]
    result = []
    init = np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))

    def add(name, z):
        loss = np.mean(np.logaddexp(0.0, z) - yt * z)
        result.append((meta["task"], len(y), meta["repeat"], name, u, loss))

    u = 0.0
    if folds:
        cv, full = r[3:5]
        yes = select(y, cv[:, 1] + cv[:, 2], cv[:, 3] + cv[:, 4])
        cols = [0, 1 + 2 * yes, 2 + 2 * yes, 8]
        c, t = cv[:, cols], full[:, cols]
        u = confidence(y, c @ np.array([0.6, 0.2, 0.1, 0.2]))
        a = np.zeros((len(y), 4))
        for k, (b, v) in enumerate(folds):
            a[v] = prefix(x[b], y[b], x[v], seed + 8192 * k)
        g = prefix(x, y, test, seed + 24576)
        np.testing.assert_array_equal(a[:, -1], c[:, 0])

    def fixed(name, w):
        if not folds:
            add(name, init)
            return
        c[:, 0] = a @ w
        t[:, 0] = g @ w
        co = combine(c, y)
        add(name, t @ co[:-1] + co[-1])

    fixed("base", [0.0, 0.0, 0.0, 1.0])
    fixed("prior", [0.0, 0.25, 0.25, 0.5])
    fixed("equal", [0.0, 0.5, 0.0, 0.5])
    for i in (0, 1):
        for lo in (0.0, 0.5):
            for high in (2, 3, 4):
                wt = lo + (1 - lo) * np.clip(u / high, 0.0, 1.0)
                w = np.zeros(4)
                w[-1] = wt
                w[i] = 1.0 - wt
                fixed(f"blend_{64 * (i + 1)}_{lo}_{high}", w)
        for prior in (0.5, 0.75):
            for strength in (2.0, 4.0, 8.0):
                name = f"fit_{64 * (i + 1)}_{prior}_{strength}"
                if not folds:
                    add(name, init)
                else:
                    design = np.column_stack([a[:, [i, 3]], c[:, 1:]])
                    final = np.column_stack([g[:, [i, 3]], t[:, 1:]])
                    co = optional(design, y, prior, strength)
                    add(name, final @ co[:-1] + co[-1])
    return result


if __name__ == "__main__":
    with (HERE.parents[1] / "outputs" / "auto064" / "pilot.pkl").open("rb") as file:
        data = pickle.load(file)
    with ProcessPoolExecutor(7) as pool:
        frame = pd.DataFrame(
            [
                r
                for result in pool.map(job, zip(pilot(), data, strict=True))
                for r in result
            ],
            columns=["task", "B", "repeat", "model", "score", "loss"],
        )
    frame.to_csv(HERE / "prefix_pilot.csv", index=False)
    print(frame.groupby(["model", "B"]).loss.mean().unstack().sort_values(64).round(6))
