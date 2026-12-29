"""Evaluate the score-based contraction on the original development cache only."""

import pickle

import numpy as np
import pandas as pd
from inputs64 import HERE
from pilot_compare import select

from boostpaths.autopair import combine


def confidence(y, z):
    p = y.mean()
    c = z - z.mean()
    return float((c @ (y - p)) / np.sqrt(max(p * (1 - p) * (c @ c), 1e-14)))


def score(row):
    meta, y, yt, x, xt = row
    init = float(np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    if x is None:
        pred = np.full(len(yt), init)
        u = 0.0
    else:
        yes = select(y, x[:, 1] + x[:, 2], x[:, 3] + x[:, 4])
        cols = [0, 1 + 2 * yes, 2 + 2 * yes, 8]
        c = combine(x[:, cols], y)
        pred = xt[:, cols] @ c[:-1] + c[-1]
        u = confidence(y, x[:, cols] @ np.array([0.6, 0.2, 0.1, 0.2]))
    policies = {"base": 1.0, "fixed85": 0.85, "fixed95": 0.95}
    for lo in (0.15, 0.35, 0.55):
        for hi in (2, 3, 4):
            policies[f"{lo}_{hi}"] = lo + (1 - lo) * np.clip(u / hi, 0.0, 1.0)
    for name, r in policies.items():
        z = init + r * (pred - init)
        yield {
            "task": meta["task"],
            "B": len(y),
            "repeat": meta["repeat"],
            "score": u,
            "model": name,
            "factor": r,
            "loss": np.mean(np.logaddexp(0.0, z) - yt * z),
        }


if __name__ == "__main__":
    with (HERE.parents[1] / "outputs" / "auto064" / "pilot.pkl").open("rb") as file:
        data = pickle.load(file)
    f = pd.DataFrame([i for row in data for i in score(row)])
    f.to_csv(HERE / "shrink_pilot.csv", index=False)
    print(f.groupby(["model", "B"]).loss.mean().unstack().round(6))
    print(
        f.groupby(
            [pd.cut(f.score, [-100, 0, 1, 2, 3, 4, 5, 100]), "model"], observed=True
        )
        .loss.mean()
        .unstack()[["base", "fixed85", "0.15_4", "0.35_3", "0.55_2"]]
    )
