"""Post hoc checks on the task and block distributions, paired across methods."""

import argparse

import numpy as np
import pandas as pd
from analysis68 import HERE, output
from decompose68 import load
from scipy.stats import binomtest


def uncertainty():
    data = load("external")
    group = pd.read_csv(HERE / "families.csv").set_index("task").family
    for i, (name, frame) in enumerate(
        [("tasks", data), ("groups", data.groupby(group).mean())]
    ):
        n = len(frame)
        rng = np.random.default_rng([680915, i])
        indices = rng.integers(n, size=(50000, n))
        for ref in ["Gate", "CatWide", "Fresh", "Always", "Off"]:
            d = (frame.Blend - frame[ref]).to_numpy()
            level = 0.975 if ref in ("Gate", "CatWide") else 0.95
            left = (1 - level) / 2
            lo, hi = np.quantile(d[indices].mean(axis=1), [left, 1 - left])
            wins = np.sum(d < -1e-12)
            losses = np.sum(d > 1e-12)
            yield {
                "unit": name,
                "other": ref,
                "n": n,
                "level": level,
                "wins": wins,
                "losses": losses,
                "sign_p": binomtest(wins, wins + losses).pvalue,
                "mean": d.mean(),
                "median": np.median(d),
                "lo": lo,
                "hi": hi,
                "without_one_high": np.max((d.sum() - d) / (n - 1)),
            }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    output(pd.DataFrame(uncertainty()), "external_uncertainty", cli.parse_args().check)
