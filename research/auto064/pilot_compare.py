"""Descriptive screening of priors on 42 previously used data sets."""

import pickle

import numpy as np
import pandas as pd
from inputs64 import HERE
from scipy.optimize import minimize
from scipy.special import expit

from boostpaths.direction import calibration_params


def select(y, f, r, penalty=0.5):
    diff = np.logaddexp(0, f) - np.logaddexp(0, r) - y * (f - r)
    return int(diff.sum() > penalty * diff.std(ddof=1) * np.sqrt(len(y)) + 1e-10)


def estimate(x, y, prior, strength=4.0):
    m = len(prior)
    penalty = np.eye(m)
    penalty[0, 1] = 1.0
    if m > 4:
        penalty[0, 3:-1] = 1.0

    def cost(w):
        d = penalty @ (w - prior)
        z = x @ w
        return np.sum(np.logaddexp(0, z) - y * z) + strength * (d @ d), x.T @ (
            expit(z) - y
        ) + 2 * strength * (penalty.T @ d)

    fit = minimize(
        cost,
        np.asarray(prior),
        jac=True,
        bounds=[(0, None)] * (m - 1) + [(None, None)],
        options={"ftol": 1e-13, "gtol": 1e-8, "maxls": 60},
    )
    return fit.x


def variants():
    for i in [None] + list(range(5, 13)) + [(6, 8), (5, 7)]:
        yield f"blend_{i}", i, 0.2, 4.0, "auto"
    for i in (0, 5, 6, 7, 8, 9, 10, 11, 12):
        yield ("Gate" if i == 0 else f"single_{i}"), i, 0, 4.0, "single"
    for pol in ("fresh", "always"):
        yield pol, None, 0, 4.0, pol
    for i in (6, 7, 8, 10):
        for a, s in ((0.1, 4.0), (0.35, 4.0), (0.2, 2.0), (0.2, 8.0)):
            yield f"weight_{i}_{a}_{s}", i, a, s, "auto"
        yield f"without_{i}", i, 0.2, 4.0, "disable"


def scores(row):
    meta, y, yt, x, xt = row
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    if x is not None:
        auto = select(y, x[:, 1] + x[:, 2], x[:, 3] + x[:, 4])
    else:
        auto = 0
    out = []
    for name, i, a, strength, pol in variants():
        if x is None:
            pred = np.full(len(yt), init)
        elif pol == "single":
            c, d = calibration_params(x[:, i], y)
            pred = c * xt[:, i] + d
        else:
            replay = auto if pol == "auto" else int(pol == "always")
            addons = [] if i is None else list(i) if isinstance(i, tuple) else [i]
            inds = [0, 1 + 2 * replay, 2 + 2 * replay, *addons]
            b = 0.2 if addons else 0.25
            if pol == "disable":
                b = 0.0
            if not addons:
                a = 0.0
            prior = np.r_[1 - b - a, b, b / 2, [a / len(addons) for _ in addons], 0]
            train = np.column_stack([x[:, inds], np.ones(len(y))])
            if pol == "disable":
                train[:, 1:3] = 0.0
            coef = estimate(train, y, prior, strength)
            if pol == "disable":
                coef[1:3] = 0.0
            pred = xt[:, inds] @ coef[:-1] + coef[-1]
        loss = np.mean(np.logaddexp(0, pred) - yt * pred)
        out.append((meta["task"], meta["B"], meta["repeat"], name, auto, loss))
    return out


if __name__ == "__main__":
    with (HERE.parents[1] / "outputs" / "auto064" / "pilot.pkl").open("rb") as file:
        data = pickle.load(file)
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(5) as pool:
        frame = pd.DataFrame(
            [r for result in pool.map(scores, data) for r in result],
            columns=["task", "B", "repeat", "model", "replay", "loss"],
        )
    frame.to_csv(HERE / "pilot.csv", index=False)
    print(frame.groupby(["model", "B"]).loss.mean().unstack().sort_values(128).round(6))
    print(frame.groupby("B").replay.mean())
