"""Descriptive risk decomposition using the known probability and the fitted logits."""

import argparse

import numpy as np
import pandas as pd
from analysis062 import CELL, HERE, KEY, estimate, read
from scipy.special import expit
from simulation import KEYS, dataset, save


def decomposition():
    main = read("main.csv").query("norm==0 and theta in [0,.5]").copy()
    baseline = []
    for h, t, i in main[KEY].drop_duplicates().itertuples(index=False, name=None):
        _, _, _, p, *_ = dataset(KEYS["main"], i, h, t)
        entropy = -np.mean(p * np.log(p) + (1 - p) * np.log1p(-p))
        baseline.append(
            {
                "shape": h,
                "theta": t,
                "rep": i,
                "offset": np.mean(p - 0.5),
                "entropy": entropy,
            }
        )
    main = main.merge(pd.DataFrame(baseline), on=KEY, validate="many_to_one")
    assert len(main) == 2048
    for metric in ("raw", "cal"):
        signal = (
            main.signal
            if metric == "raw"
            else main.signal * main.slope + main.offset * main.intercept
        )
        main[metric + "_aligned"] = signal
        main[metric + "_magnitude"] = main[metric] - np.log(2) + signal
        assert main[metric + "_magnitude"].min() > -1.0e-13
    # Bayes entropy of the sign-switch law is exactly independent of theta.
    assert main.groupby(["shape", "rep"]).entropy.std().max() < 1.0e-14
    assert np.isclose(
        main.loc[main["shape"] == "sign", "entropy"].mean(),
        np.logaddexp(0.0, 1.5) - 1.5 * expit(1.5),
    )
    means = (
        main.groupby([*CELL, "model"])[
            [
                "entropy",
                "raw",
                "cal",
                "raw_aligned",
                "raw_magnitude",
                "cal_aligned",
                "cal_magnitude",
            ]
        ]
        .mean()
        .reset_index()
    )
    effects = []
    for metric in ("raw_aligned", "raw_magnitude", "cal_aligned", "cal_magnitude"):
        v = main.pivot(index=KEY, columns="model", values=metric)
        for rival in ("early", "rand", "fb"):
            for (h, t), x in (v.gate - v[rival]).groupby(level=CELL):
                effects.append(
                    dict(shape=h, theta=t, rival=rival, metric=metric, **estimate(x))
                )
    return means, pd.DataFrame(effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, table in zip(
        ("decomposition", "components"), decomposition(), strict=True
    ):
        save(table, HERE / (name + ".csv"), args.check)
