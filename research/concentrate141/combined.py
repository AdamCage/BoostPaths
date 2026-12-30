"""Exploratory paired analysis of three outer splits with three refits per prediction."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from research.concentrate139 import comparison


ROOT = Path("results")
OUTERS = (131011, 131012, 131013)
ARMS = ("concentrated", "mean")
LIBS = tuple(comparison.LIBS)
METRICS = tuple(comparison.METRICS)
SCORES = ["logloss", "brier", "auc", *METRICS]
SHAPE = ["n", "n_test", "groups", "features"]
FIELDS = ["outer", "task", "model", "eligible", *SHAPE, *SCORES]
KEYS = ["task", "model"]


def read(first, extra):
    """The original task files predate the outer column."""
    base = pd.read_csv(ROOT / str(first) / "tasks.csv")
    more = pd.read_csv(ROOT / str(extra) / "tasks.csv")
    if ("outer" in base and not base.outer.eq(OUTERS[0]).all()
            or "outer" not in more or not more.outer.isin(OUTERS[1:]).all()):
        raise ValueError("Unexpected source split")
    return pd.concat([base.assign(outer=OUTERS[0]), more], ignore_index=True)


def validate(frame, models):
    if (not set(FIELDS).issubset(frame.columns) or len(frame) != 20*len(models)*len(OUTERS)
            or set(frame.outer) != set(OUTERS) or set(frame.model) != set(models)
            or frame.task.nunique() != 20 or frame[FIELDS].isna().any().any()
            or frame.duplicated(["outer", *KEYS]).any()
            or not pd.api.types.is_bool_dtype(frame.eligible) or not frame.eligible.all()):
        raise ValueError("Missing or repeated task, model or outer split")
    scores = frame[SCORES].to_numpy(dtype=float)
    shape = frame[SHAPE].to_numpy(dtype=float)
    if (not np.isfinite(scores).all() or (scores < 0).any() or (scores[:, 1:] > 1).any()
            or not np.isfinite(shape).all() or (shape != np.floor(shape)).any()
            or not frame.n.eq(32).all() or (frame.n_test < frame.n).any()
            or (frame.groups < 4).any() or (frame.features < frame.groups).any()
            or not frame.groupby("task")["groups"].nunique().eq(1).all()):
        raise ValueError("Invalid metric, test size or field count")


def restore(frame):
    """Recover the three count statistics BEFORE taking cross-split means."""
    frame = frame.copy()
    for name, scale in zip(METRICS, (2*frame.n*frame.groups, 3*frame.n, 256*frame.n), strict=True):
        frame[name] = (frame[name]*scale).round()/scale
    return frame


def aggregate(frame):
    """Use exactly one equally weighted row per task and method."""
    return (frame.groupby("model", as_index=False)[[*SCORES, "rank"]].mean()
            .sort_values("logloss", kind="stable").reset_index(drop=True))


def contrasts(pooled):
    """Run the same paired functions as 139 without a second 32-row quantization."""
    losses = pooled.pivot(index="task", columns="model", values="logloss")
    predictive, effects = [], []
    for model, other in (ARMS, ARMS[::-1]):
        data = pooled.replace({"model": {model: "tail", other: "compact_six"}})
        bounds = comparison.run.match.bounds(data.assign(eligible=True))
        bounds["competitor"] = bounds.competitor.replace({"compact_six": other})
        effects.append(bounds.assign(model=model))
        for ref in (*LIBS, other):
            primary = ref in LIBS
            level = 1-.05/(3 if primary else 1)
            row = comparison.run.bench.previous.paired(losses[model], losses[ref], level)
            negative = row["high"] < 0
            stable = row["loo_high"] < 0
            predictive.append(dict(model=model, reference=ref, tasks=len(losses),
                                   family="libraries" if primary else "internal",
                                   upper_negative=negative, loo_negative=stable,
                                   confirmed=negative and stable, **row))
    quality = pd.DataFrame(predictive)
    quality["family_pass"] = quality.groupby(["model", "family"]).confirmed.transform("all")
    return quality, pd.concat(effects, ignore_index=True)


def combine(ours, controls):
    """Validate all three original grids and pool only within a task and method."""
    validate(ours, ARMS)
    validate(controls, LIBS)
    if set(ours.task) != set(controls.task):
        raise ValueError("Unmatched task rosters")
    details, means = [], []
    for outer in OUTERS:
        left, right = (frame.loc[frame.outer == outer, FIELDS] for frame in (ours, controls))
        checked = comparison.compare(left, right)
        frame = restore(pd.concat([left, right], ignore_index=True))
        frame["rank"] = frame.groupby("task").logloss.rank()
        split = aggregate(frame)
        # Match the checked first-stage values even if ranking ties differ in order.
        fields = ["logloss", *METRICS]
        np.testing.assert_allclose(split.set_index("model").sort_index()[fields],
                                   checked["combined"].set_index("model").sort_index()[fields],
                                   rtol=0., atol=1e-14)
        means.append(split.assign(outer=outer)[["outer", *split.columns]])
        details.append(frame)
    all_rows = pd.concat(details, ignore_index=True).sort_values([*KEYS, "outer"])
    grouped = all_rows.groupby(KEYS, sort=True)
    pooled = grouped[SCORES].mean().reset_index()
    pooled.insert(2, "splits", grouped.size().to_numpy())
    if not pooled.splits.eq(3).all() or len(pooled) != 100:
        raise ValueError("Incomplete three-split means")
    # Re-rank means, not the mean of per-split ranks or the three-library rank.
    pooled["rank"] = pooled.groupby("task").logloss.rank()
    quality, effects = contrasts(pooled)
    return dict(combined=aggregate(pooled), predictive=quality, effects=effects,
                pooled=pooled, by_split=pd.concat(means, ignore_index=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    tables = combine(read(139, 141), read(140, 142))
    for name, result in tables.items():
        path = ROOT / "142" / (name+".csv")
        blob = result.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif not path.exists() or path.read_bytes() != blob:
            raise ValueError(f"Changed table {path}")
    print("Exploratory post hoc, 20 tasks x 3 outer splits")
    print(tables["combined"].round(6).to_string(index=False))
    primary = tables["predictive"].query("model == 'concentrated'")
    print(primary[["reference", "delta", "low", "high", "loo_high"]].round(6).to_string(index=False))
    print(tables["effects"].groupby(["model", "family"]).pass_3pp.sum())


if __name__ == "__main__":
    main()
