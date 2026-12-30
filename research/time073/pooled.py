"""Exploratory: pool all five splits with exactly one fitted procedure per library."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.hybrid071.analyze import estimates
from research.sparse072.panel import inventory


def load():
    with gzip.open("results/072/runs.jsonl.gz", "rt") as f:
        rows = [r for r in map(json.loads, f) if r["stage"] == "transfer"]
    with gzip.open("results/073/runs.jsonl.gz", "rt") as f:
        for record in map(json.loads, f):
            rows.append(dict(record, **record["first"]))
    df = pd.DataFrame(rows)
    grouped = df.groupby(["task", "model"])
    if (len(grouped) != 84 * 6 or not (grouped.seed.nunique() == 5).all()
            or df.duplicated(["task", "model", "seed"]).any()):
        raise ValueError("Incomplete paired series")
    df["stage"] = "single_fit"
    df[["wall", "cpu", "predict"]] = np.nan  # Separate cost protocols.
    return df


def summarize():
    rows = load()
    tasks, effects = estimates(rows, "sparse", ("catboost", "lightgbm", "xgboost"))
    tasks["group"] = tasks.task.map(lambda task: inventory()[task]["group"])
    stats = []
    rng = np.random.default_rng(73013)
    for basis in ("task", "group"):
        losses = tasks.pivot_table(index=basis, columns="model", values="logloss")
        boot = rng.integers(len(losses), size=(20000, len(losses)))
        for model in losses.columns.drop("sparse"):
            d = (losses["sparse"] - losses[model]).to_numpy()
            level = 1 - 0.05 / (2 if model in ("soft", "trees") else 3)
            lo, hi = np.quantile(d[boot].mean(axis=1), [(1 - level) / 2, (1 + level) / 2])
            stats.append(dict(basis=basis, units=len(losses), model=model, delta=d.mean(),
                              low=lo, high=hi, wins=int((d < -1e-12).sum())))
    return {"tasks": tasks, "effects": effects, "bootstrap": pd.DataFrame(stats)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    for name, frame in summarize().items():
        target = Path("results/073") / f"pooled_{name}.csv"
        content = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if args.build:
            target.write_bytes(content)
        elif target.read_bytes() != content:
            raise ValueError(f"{target} mismatch")
        if name != "tasks":
            print(frame.round(6).to_string(index=False))
