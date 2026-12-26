"""Descriptive resampling of previously visible tasks; no confirmatory inference."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OBS = set(pd.read_csv("research/development-registry.csv").query('kind=="uci-observed"').task)


def summarize(df, name, rng):
    n = len(df)
    idx = np.hstack([rng.choice(np.flatnonzero(df.panel == p), size=(20000, (df.panel == p).sum()))
                     for p in (28, 33)])
    pairs = ([("L", "Q"), ("L", "I"), ("L", "greedy")] if name.startswith("roots")
             else [("Lf", "L"), ("Qf", "Q"), ("L", "I"), ("Lf", "G"), ("Lf", "E")])
    for a, b in pairs:
        d = df[a]-df[b]
        low, high = np.quantile(d.to_numpy()[idx].mean(1), [.025, .975])
        omit = (d.sum()-d)/(n-1)
        record = dict(data=name, pair=a+"-"+b, n=n, delta=d.mean(), sd=d.std(), median=d.median(),
                      wins=(d < -1e-12).sum(), ties=(d.abs() <= 1e-12).sum(),
                      p025=low, p975=high, loo_min=omit.min(), loo_max=omit.max(),
                      observed=d[df.index.isin(OBS)].mean(), worst=d.idxmax(), harm=d.max())
        if "40" in name:
            print(name, a, b, *(round(record[k], 7) for k in ("delta", "p025", "p975", "observed")),
                  record["wins"], record["worst"], round(record["harm"], 7))
        yield record


def main():
    rng = np.random.default_rng(586422)
    rows = []
    for stem, field in (("roots", "setting"), ("trees", "step"), ("nested", "step")):
        data = pd.read_csv(HERE / (stem+".csv"))
        for t, v in data.groupby(field):
            if stem != "nested":
                w = v.groupby("task").mean(numeric_only=True)
                assert len(w) == 42
                rows.extend(summarize(w, f"{stem}_{t}", rng))
            else:
                x, y = [u.groupby("task").mean(numeric_only=True) for _, u in v.groupby("n")]
                assert len(x) == 22 and (x.index == y.index).all()
                interaction = x-y
                interaction["panel"] = x.panel
                for df, suffix in ((x, "128"), (y, "512"), (interaction, "interaction")):
                    rows.extend(summarize(df, f"nested_{t}_{suffix}", rng))
    with (HERE / "sensitivity.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
