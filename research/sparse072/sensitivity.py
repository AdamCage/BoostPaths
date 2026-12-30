"""Additional descriptive checks. Reweight broad themes and inspect the tails."""
import argparse
from pathlib import Path

import pandas as pd

from research.hybrid071.analyze import interval
from .panel import inventory


def summarize(series, stage):
    root = Path("results") / series
    tasks = pd.read_csv(root / "tasks.csv")
    tasks = tasks[tasks.stage == stage]
    x = tasks.pivot(index="task", columns="model", values="logloss")
    if len(x) != 84 or x.isna().any().any():
        raise ValueError("Incomplete panel")
    sizes = tasks.groupby("task").n_train.mean()
    group = pd.Series({k: inventory()[k]["group"] for k in x.index})
    if not group.str.len().gt(0).all():
        raise ValueError("Empty group")
    variants = {"themes": x.groupby(group).mean(), "train_lt_1000": x[sizes < 1000],
                "train_ge_1000": x[sizes >= 1000]}
    out = []
    for name, table in variants.items():
        for model in table.columns.drop("sparse"):
            d = table["sparse"] - table[model]
            level = 1 - 0.05 / (2 if model in ("trees", "soft") else 3)
            lo, hi = interval(d, level)
            out.append(dict(series=series, stage=stage, group=name, n=len(d), model=model,
                            sparse=table["sparse"].mean(), other=table[model].mean(),
                            mean=d.mean(), low=lo, high=hi, wins=(d < -1e-12).sum()))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    for series, stage in (("072", "transfer"), ("073", "ensemble")):
        df = pd.DataFrame(summarize(series, stage))
        print(df.round(6).to_string(index=False))
        target = Path("results") / series / "sensitivity.csv"
        csv = df.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if args.build:
            target.write_bytes(csv)
        elif target.read_bytes() != csv:
            raise ValueError(f"Mismatch in {target}")
