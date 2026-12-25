"""Prespecified paired comparisons of split penalties and boosting implementations, 052–053."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from . import temporal_core as c, temporal_metrics as tm
from .penalty_engines import fit_paths
from .penalty_verify import seal, verify

SIZES = (1000, 3000, 5000, 10000)
LENGTHS = (10, 20, 40, 60, 80)
METHODS = {
    "lightgbm": {}, "path": {"penalty": .5}, "weak": {"penalty": .125},
    "zero": {"penalty": .5, "history": "zero"},
    "shuffle": {"penalty": .5, "history": "shuffle"}, "l2": {"l2": 30.},
    "catboost": {}, "xgboost": {}, "sklearn": {},
}
REPS = 48
PERIODS = ("train", "validation", "test", "holdout")
HORIZONS = ("stationary", "shift", "joint")


def simulation(world, window, n):
    seed = c.seed_for(52, world, window)
    train = c.draw(world, 10000, seed + 1)
    return dict(train=c.Cohort(train.X[:n], train.y[:n]), validation=c.draw(world, 1500, seed + 2),
                test=c.draw(world, 2000, seed + 3), stationary=c.draw(world, 2400, seed + 4),
                shift=c.draw(world, 2400, seed + 4, 1.25),
                joint=c.draw(world, 2400, seed + 4, 1.25, concept=True))


def loss(y, z):
    return float((np.logaddexp(0., z) - y * z).mean())


def validation_choice(y, raw):
    return min(LENGTHS, key=lambda t: loss(y, raw[:, t - 1]))


def metrics(y, path, shape):
    z = path[:, -1]
    count = int(y.sum())
    if not 0 < count < len(y):
        raise ValueError("AUC needs two classes")
    out = dict(loss=loss(y, z), auc=tm._auc(z, y == 1, count),
               brier=float(np.square(expit(z) - y).mean()))
    if shape:
        v = np.diff(path, axis=1)  # v2...vt, no intercept
        centered = v - v.mean(axis=1, keepdims=True)
        out.update(C=float(np.square(np.diff(v, axis=1)).sum()/len(y)),
                   Cpi=float(2 * np.square(centered).sum()/len(y)))
    return out


def describe(blocks, paths, rounds):
    scores = {k: metrics(b.y, paths[k][:, :rounds], k not in ("validation", "test"))
              for k, b in blocks.items()}
    for h in tuple(blocks)[3:]:
        data = (scores["train"], scores["validation"], scores["test"], scores[h])
        fields = {p + "_" + name: v for p, d in zip(PERIODS, data, strict=True)
                  for name, v in d.items()}
        future = data[-1]["loss"] - data[-2]["loss"]
        yield dict(horizon="real" if h == "holdout" else h, rounds=rounds, **fields,
                   S=float(np.std([r["loss"] for r in data])),
                   D=abs(future), future=future, auc_gap=data[0]["auc"] - data[-1]["auc"],
                   auc_sd=float(np.std([r["auc"] for r in data])),
                   constant=int(np.ptp(paths[h][:, rounds-1]) == 0.))


def fit_cell(blocks, seed, **keys):
    train = blocks["train"]
    if np.unique(train.y).size != 2:
        return []
    if tuple(blocks) not in (PERIODS, (*PERIODS[:3], *HORIZONS)):
        raise ValueError("Unexpected order of periods")
    # shift and joint share exactly the same features. Predict those rows only once.
    names = [name for name in blocks if name != "joint"]
    all_x = np.vstack([blocks[k].X for k in names])
    cuts = np.cumsum([len(blocks[k].y) for k in names])[:-1]
    if "joint" in blocks:
        np.testing.assert_array_equal(blocks["shift"].X, blocks["joint"].X)
    rows = []
    for method, params in METHODS.items():
        engine = method if method in ("catboost", "xgboost", "sklearn") else "lightgbm"
        raw = fit_paths(engine, train.X, train.y, all_x, seed=seed, rounds=max(LENGTHS), **params)
        paths = dict(zip(names, np.split(raw, cuts), strict=True))
        if "joint" in blocks:
            paths["joint"] = paths["shift"]
        selected = validation_choice(blocks["validation"].y, paths["validation"])
        for mode, t in (("fixed", max(LENGTHS)), ("selected", selected)):
            for values in describe(blocks, paths, t):
                rows.append(dict(**keys, mode=mode, method=method, **values))
    return rows


def job(stage, source, window, repeat, n):
    if stage == 52:
        blocks = simulation(source, window, n)
        seed = c.seed_for(52, source, window) + 9
    else:
        from . import penalty_real as real
        blocks = real.blocks(source, window, n, repeat)
        seed = 53000000 + 100000 * int(source == "prosper") + 100 * window + repeat
    return fit_cell(blocks, seed, source=source, window=window, repeat=repeat, n=n)


def run(stage, jobs):
    from .penalty_oracle import has_patch
    if not has_patch():
        raise RuntimeError("Run native/build.py and set PYTHONPATH to outputs/lgb-path")
    if stage == 52:
        windows, repeats = dict.fromkeys(c.WORLDS, REPS), 1
    else:
        from . import penalty_real as real
        windows, repeats = real.WINDOWS, real.REPEATS
    args = [(stage, src, w, r, n) for src, count in windows.items()
            for w in range(count) for r in range(repeats) for n in SIZES]
    results = [None] * len(args)
    start = perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        pending = {pool.submit(job, *task): i for i, task in enumerate(args)}
        for j, future in enumerate(as_completed(pending), 1):
            results[pending[future]] = future.result()
            if j % 32 == 0 or j == len(args):
                print(f"{j}/{len(args)} cells, {perf_counter()-start:.1f} seconds", flush=True)
    records = [row for rows in results for row in rows]
    if len(records) != (576 * 3 if stage == 52 else 255) * 2 * len(METHODS):
        raise ValueError("Missing or unexpected cells")
    out = {"runs.csv.gz": c.packed(records)}
    if stage == 53:
        out.update({"sampling.csv": c.csv_bytes(real.sampling_rows()),
                    "drift.csv": c.csv_bytes(real.drift_rows())})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=[52, 53])
    parser.add_argument("action", choices=["run", "summarize", "verify", "refit"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    a = parser.parse_args()
    folder = a.out or Path(f"results/{a.stage:03}")
    if a.action == "run":
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError(folder)
        for k, v in run(a.stage, a.jobs).items():
            (folder / k).write_bytes(v)
        return
    from .penalty_analysis import analyze
    extra = ["penalty_trials", "penalty_analysis", "paths"]
    inputs = ["runs.csv.gz"]
    if a.stage == 53:
        extra += ["penalty_real", "temporal_real", "temporal_sba", "temporal_consumer"]
        inputs += ["sampling.csv", "drift.csv"]
    if a.action == "summarize":
        output = analyze(a.stage, folder)
        for k, v in output.items():
            (folder / k).write_bytes(v)
        seal(a.stage, folder, extra, [*inputs, *output])
    verify(a.stage, folder)
    checks = analyze(a.stage, folder)
    if a.action == "refit":
        checks.update(run(a.stage, a.jobs))
    for k, v in checks.items():
        if v != (folder / k).read_bytes():
            raise ValueError(f"{k} differs")
    print("Recomputed", ", ".join(checks))


if __name__ == "__main__":
    main()
