"""Audit completeness and derive task-level paired estimates from either archive."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def interval(x, level):
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Invalid sample for paired interval")
    half = t.ppf(0.5 + level / 2, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return float(x.mean() - half), float(x.mean() + half)


def check(rows, expected, versions):
    seen = set()
    signatures = {}
    for r in rows:
        stage, task, seed, model = key = tuple(r[k] for k in ("stage", "task", "seed", "model"))
        if key in seen or key not in expected:
            raise ValueError(f"Unexpected or repeated result {key}")
        seen.add(key)
        if r["version"] != versions[stage]:
            raise ValueError(f"Wrong version {key}")
        identity = (r["n_train"], r["n_test"], r["features"], r["data_hash"])
        if signatures.setdefault(key[:3], identity) != identity:
            raise ValueError(f"Different data for the same split {key}")
        for field in ("logloss", "brier", "auc", "cpu", "wall", "predict"):
            if not np.isfinite(r[field]) or r[field] < 0:
                raise ValueError(f"Bad {field} in {key}")
        if r["brier"] > 1 or r["auc"] > 1 or len(bytes.fromhex(r["pred_hash"])) != 32:
            raise ValueError(f"Invalid record {key}")
        if "trials" in r:
            best = min(r["trials"], key=lambda a: a["val_loss"])
            if any(best[k] != r[k] for k in ("rounds", "val_loss", "config")):
                raise ValueError(f"Incorrect selection {key}")
            if "counts" in r and sum(r["counts"].values()) != r["rounds"]:
                raise ValueError(f"Incomplete path {key}")
        else:
            if min(r["weights"]) < 0 or not np.isclose(sum(r["weights"]), 1):
                raise ValueError(f"Bad path weights {key}")
            if not all(1 <= i <= m for i, m in zip(r["rounds"], r["evaluated"], strict=True)):
                raise ValueError(f"Invalid horizon {key}")
            if "counts" in r and sum(r["counts"].values()) != r["rounds"][1]:
                raise ValueError(f"Incomplete hybrid path {key}")
    if expected - seen:
        raise ValueError(f"{len(expected - seen)} missing runs, e.g. {sorted(expected - seen)[:4]}")


def estimates(df, primary, baselines):
    tasks = df.groupby(["stage", "task", "model"], as_index=False).agg(
        n_train=("n_train", "mean"), n_test=("n_test", "mean"), features=("features", "mean"),
        splits=("seed", "size"), logloss=("logloss", "mean"), auc=("auc", "mean"),
        brier=("brier", "mean"), cpu=("cpu", "mean"), wall=("wall", "mean"),
        predict=("predict", "mean"))
    rows = []
    for stage, group in tasks.groupby("stage"):
        means = group.groupby("model").mean(numeric_only=True)
        loss = group.pivot(index="task", columns="model", values="logloss")
        for model in means.index:
            summary = means.loc[model]
            row = dict(stage=stage, model=model, tasks=len(loss), logloss=summary.logloss,
                       auc=summary.auc, brier=summary.brier, cpu=summary.cpu, wall=summary.wall,
                       predict=summary.predict)
            if model != primary:
                level = 1 - 0.05 / (3 if model in baselines else 2)
                d = loss[primary] - loss[model]
                lo, hi = interval(d, level)
                loo = (d.sum() - d) / (len(d) - 1)
                row.update(delta=d.mean(), reduction=1 - loss[primary].mean() / loss[model].mean(),
                           level=level, low=lo, high=hi, upper_1pct=interval(d + 0.01 * loss[model], level)[1],
                           wins=(d < -1e-12).sum(), losses=(d > 1e-12).sum(), harm_01=(d > 0.01).sum(),
                           loo_low=loo.min(), loo_high=loo.max(), median=d.median(),
                           worst=d.idxmax(), best=d.idxmin())
            rows.append(row)
    return tasks, pd.DataFrame(rows)


def process(series, build):
    if series == "071":
        from . import run as bench
        primary = "split"
        stages = ("development", "external")
        versions = dict.fromkeys(stages, bench.fingerprint())
        cache = {stage: bench.CACHE for stage in stages}
        baselines = bench.BASELINES
    else:
        from research.sparse072 import run as bench
        primary = "sparse"
        stages = ("pilot", "transfer")
        versions = {stage: bench.version(stage) for stage in stages}
        cache = {stage: bench.ROOT / stage for stage in stages}
        baselines = bench.run.BASELINES
    out = Path("results") / series
    expected = {(stage, task, seed, model) for stage in stages
                for task, seed in bench.jobs(stage) for model in bench.METHODS}
    archive = out / "runs.jsonl.gz"
    if build:
        rows = []
        for stage, task, seed, model in sorted(expected):
            raw = (cache[stage] / f"{task}-{seed}-{model}.json").read_text(encoding="utf-8")
            rows.append(dict(stage=stage, **json.loads(raw)))
    else:
        with gzip.open(archive, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
    check(rows, expected, versions)
    tasks, effects = estimates(pd.DataFrame(rows), primary, baselines)
    if build:
        blob = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)
        archive.write_bytes(gzip.compress(blob.encode(), mtime=0))
    for filename, frame in (("tasks.csv", tasks), ("effects.csv", effects)):
        content = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")
        if build:
            (out / filename).write_bytes(content.encode())
        elif (out / filename).read_bytes() != content.encode():
            raise ValueError(f"Recalculation mismatch for {series}/{filename}")
    print(f"{series}: {len(rows)} runs, {len(tasks)} task/model combinations")
    print(effects.round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("series", choices=["071", "072"])
    parser.add_argument("--build", action="store_true", help="Replace archive and CSVs from local cache")
    args = parser.parse_args()
    process(args.series, args.build)
