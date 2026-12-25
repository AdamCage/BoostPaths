"""CLI for the independent, prespecified four-period simulations 036–040."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from . import temporal_core as c, temporal_inference as inference


def models(stage, train, validation, seed):
    if stage <= 38:
        for profile in c.PROFILES:
            for start in range(8):
                model = c.lightgbm(train.X, train.y, profile, seed+10+start)
                yield profile, start, model, None, []
    else:
        from .temporal_treatments import interventions
        yield from interventions(stage, train, validation, seed)


def run_history(job):
    stage, world, r = job
    blocks = c.simulation(stage, world, r)
    seed = c.seed_for(stage, world, r)
    keys = dict(world=world, rep=r)
    drift = [dict(**keys, **row) for row in c.drift_rows(blocks)]
    rows, gaps, grid = [], [], []
    for method, start, model, length, choices in models(stage, blocks["train"], blocks["validation"], seed):
        identity = dict(**keys, method=method, start=start)
        path, scores = c.evaluate(model, blocks, length)
        for period, score in scores.items():
            rows.append(dict(**identity, period=period, **path, **score))
        for horizon in c.OUTCOMES[stage]:
            gaps.append(dict(**identity, horizon=horizon, **c.differences(scores, horizon)))
        grid.extend(dict(**identity, **choice) for choice in choices)
    return rows, gaps, drift, grid


def train(stage, jobs):
    tasks = [(stage, world, r) for world in c.WORLDS for r in range(c.REPS)]
    tables = [[], [], [], []]
    start = perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        for i, batch in enumerate(pool.map(run_history, tasks), 1):
            for dest, group in zip(tables, batch, strict=True):
                dest.extend(group)
            if i % 24 == 0:
                print(i, "histories", round(perf_counter()-start, 1), "seconds", flush=True)
    data = {"metrics.csv.gz": c.packed(tables[0]), "gaps.csv.gz": c.packed(tables[1]),
            "drift.csv": c.csv_bytes(tables[2])}
    if tables[3]:
        data["validation.csv"] = c.csv_bytes(tables[3])
    return data


def inputs(stage):
    modules = ["temporal_core", "temporal_metrics", "temporal_sim", "temporal_inference"]
    if stage == 38:
        modules.append("temporal_meta")
    if stage >= 39:
        modules += ["temporal_treatments", "lgb_history", "priority", "trajectory",
                    "permutation_average", "random_priority", "expected_priority"]
    paths = ["env/regularization/uv.lock", "research/temporal-plan.md",
             "research/temporal-metrics.md", f"research/protocols/{stage:03}.md"]
    return {f: c.digest(f) for f in paths+[f"src/boostpaths/{m}.py" for m in modules]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=range(36, 41))
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    stage = args.stage
    folder = args.out or Path(f"results/{stage:03}")
    snapshot = inputs(stage)
    if args.action == "run":
        folder.mkdir(exist_ok=True, parents=True)
        if any(folder.iterdir()):
            raise FileExistsError("Use a new archive directory")
        start = perf_counter()
        raw = train(stage, args.jobs)
        elapsed = perf_counter()-start
        for k, v in raw.items():
            (folder/k).write_bytes(v)
        derived = inference.analyze(stage, folder)
        for k, v in derived.items():
            (folder/k).write_bytes(v)
        if snapshot != inputs(stage):
            raise ValueError("Inputs changed during fitting")
        n = {36:24, 37:24, 38:24, 39:18, 40:17}[stage]
        info = dict(inputs=snapshot, stage=stage, jobs=args.jobs, seconds=elapsed,
                    histories=len(c.WORLDS)*c.REPS, fits=n*len(c.WORLDS)*c.REPS,
                    python=platform.python_version(),
                    packages={p:version(p) for p in ("lightgbm", "numpy", "numba", "scipy")},
                    files={k:c.digest(folder/k, True) for k in (*raw, *derived)})
        (folder/"manifest.json").write_bytes(c.encode(info))
    info = json.loads((folder/"manifest.json").read_bytes())
    if (snapshot != info["inputs"] or info["stage"] != stage or
            any(c.digest(folder/k, True) != h for k, h in info["files"].items())):
        raise ValueError("Input or output hash mismatch")
    expected = inference.analyze(stage, folder)
    if args.refit:
        expected.update(train(stage, args.jobs))
    for k, v in expected.items():
        if (folder/k).read_bytes() != v:
            raise ValueError(f"Different {k}")
    print("Verified", info["fits"], "fits, refit =", args.refit)
    print(json.loads(expected["summary.json"])["primary"])


if __name__ == "__main__":
    main()
