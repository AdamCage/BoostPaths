"""049. Evaluate fixed ridge forecasts by integrating over historical diagnostic labels."""
import argparse
from pathlib import Path

import numpy as np

from . import early_archive as arc, factorial_core as fc, factorial_forecast as ff
from . import factorial_decompose as kernel, factorial_stats as stats, temporal_core as c
from . import factorial_replay as replay

SOURCE = Path("results/048")
RAW = "conditional.csv.gz"
REPLAY = ("original.csv", "redraws.csv.gz")
PENALTIES = ("base", "order", "base_strong", "order_strong")
METHODS = (*PENALTIES, *(f"shuffle{i}" for i in range(8)))
COLUMNS = ("variance", "squared_bias", "expected_mse", "observed_mse", "weight_norm")
COMPARISONS = (("base", "order"), ("shuffle", "order"), ("base_strong", "order_strong"),
               ("base_strong", "order"), ("base", "base_strong"))


def inputs():
    files = ("research/protocols/048.md", "research/diagnostic-replay.md",
             "results/047/manifest.json", "results/047/forecasts.csv", "results/047/targets.csv",
             *("results/048/" + f for f in
             (*ff.FROZEN, "targets.csv.gz", "manifest.json")))
    return {**ff.inputs(), **arc.inputs(49, ("factorial_noise", "factorial_decompose",
                                            "factorial_stats", "factorial_mechanism",
                                            "factorial_replay"), files)}


def redraw(folder, jobs, write):
    results = arc.parallel(replay.job, replay.keys(), jobs)
    original, draws = zip(*results, strict=True)
    rmse = np.sqrt(np.mean(draws, axis=0))
    rows = [dict(draw=j, base=b, order=o, gain=b-o) for j, (b, o) in enumerate(rmse)]
    arc.write_or_check(folder / REPLAY[0], c.csv_bytes(original), write)
    arc.write_or_check(folder / REPLAY[1], c.packed(rows), write)


def sensitivity(folder):
    original, draws = [c.table(folder / f) for f in REPLAY]
    if ([(r["world"], int(r["rep"])) for r in original] != replay.keys() or
            [int(r["draw"]) for r in draws] != list(range(replay.DRAWS))):
        raise ValueError("Wrong 047 history or redraw indices")
    gains = np.array([float(r["gain"]) for r in draws])
    if any(float(r["base"]) - float(r["order"]) != float(r["gain"]) for r in draws):
        raise ValueError("Inconsistent redraws")
    parts = {k: np.mean([float(r[k]) for r in original]) for k in original[0]
             if k not in ("world", "rep")}
    def gain(field):
        return np.sqrt(parts["base_"+field]) - np.sqrt(parts["order_"+field])
    observed = gain("observed_mse")
    lo, median, hi = np.quantile(gains, [.025, .5, .975])
    return dict(observed_gain=observed, integrated_gain=gain("expected_mse"),
                redraws=len(gains), positive=int(sum(gains > 0)),
                at_least_original=int(sum(gains >= observed)), low=lo, median=median,
                high=hi, mean=gains.mean(), **parts)


def checked(folder):
    archive = ff.read(SOURCE)
    targets = kernel._targets()
    samples = c.table(folder / RAW)
    if len(samples) != len(archive) * len(METHODS):
        raise ValueError("Incomplete noise archive")
    output = np.empty((len(archive), len(METHODS), len(COLUMNS)))
    maximum = 0.
    for i, pred in enumerate(archive):
        k, h = ff.key_of(pred), pred["horizon"]
        target = targets[(*k[:5], h)][-1]
        for j, method in enumerate(METHODS):
            r = samples[i * len(METHODS) + j]
            if ff.key_of(r) != k or r["horizon"] != h or r["method"] != method:
                raise ValueError("Mismatched paired observations")
            error = abs(float(pred[method]) - float(r["prediction"]))
            maximum = max(error, maximum)
            v, b, risk, actual, norm = output[i, j] = [float(r[col]) for col in COLUMNS]
            if (not error <= 1e-10 or v < 0 or norm < 0 or risk != b + v
                    or abs((float(r["oracle"])-target)**2 - b) > 1e-14
                    or abs((float(r["prediction"])-target)**2 - actual) > 1e-14):
                raise ValueError("Prediction, oracle or loss decomposition changed")
    x = output.reshape(len(fc.keys(49)), len(fc.CELLS), len(ff.HORIZONS),
                       len(METHODS), len(COLUMNS))
    if not np.isfinite(x).all() or not np.array_equal(x[:, :, 1, :, 0], x[:, :, 2, :, 0]):
        raise ValueError("Invalid components or changing variance under identical X")
    return maximum, {**{k: x[:, :, :, j] for j, k in enumerate(PENALTIES)},
                     "shuffle": x[:, :, :, len(PENALTIES):].mean(axis=3)}


def analyze(folder):
    max_error, data = checked(folder)
    w = stats.weights(49)
    cells, levels, differences, checks = [], [], [], []
    for h, horizon in enumerate(ff.HORIZONS):
        for method, matrix in data.items():
            for j, cell in enumerate(fc.CELLS):
                parts = matrix[:, j, h].mean(axis=0)
                cells.append(dict(**dict(zip(ff.FACTORS, cell)), horizon=horizon, method=method,
                                  **dict(zip(COLUMNS, parts))))
            for d, n in enumerate(fc.LEVELS):
                values = matrix[:, d::2, h].mean(axis=1)
                mean = values.mean(axis=0)
                unit = dict(horizon=horizon, diag_n=n, method=method)
                levels.append(dict(**unit, **dict(zip(COLUMNS, mean)),
                                   expected_rmse=np.sqrt(mean[2]), observed_rmse=np.sqrt(mean[3])))
                checks.append(dict(**unit, **stats.contrast("observed_minus_expected",
                                   w @ (values[:, 3] - values[:, 2]), 1)))
        for left, right in COMPARISONS:
            diff = (data[left] - data[right])[:, :, h]
            samples = [w @ diff[:, d::2].mean(axis=1) for d in (0, 1)]
            for level, sample in zip(("150", "1500", "150-1500"),
                                     (*samples, samples[0] - samples[1]), strict=True):
                for i, col in enumerate(COLUMNS[:4]):
                    differences.append(dict(horizon=horizon, left=left, right=right,
                                            diagnostic=level, **stats.contrast(col, sample[:, i], 1)))
    gains = (data["base"] - data["order"])[:, :, ff.HORIZONS.index("far")]
    small, large = (w @ gains[:, d::2].mean(axis=1) for d in (0, 1))
    change = small - large
    primary = [stats.contrast(name, values, 5) for name, values in (
        ("variance_150", small[:, 0]), ("squared_bias_150", small[:, 1]),
        ("variance_change", change[:, 0]), ("squared_bias_change", change[:, 1]),
        ("total_change", change[:, 2]))]
    summary = dict(histories=len(gains), predictions=len(gains) * 16 * 3 * len(METHODS),
                   max_replay_error=max_error, primary=primary, supplement047=sensitivity(folder))
    tables = {"cells.csv": cells, "levels.csv": levels, "differences.csv": differences,
              "noise_checks.csv": checks}
    return {**{k: c.csv_bytes(rows) for k, rows in tables.items()},
            "summary.json": c.encode(summary)}


def run(folder, mode, jobs):
    snapshot = inputs()
    write = mode == "run"
    kernel._targets.cache_clear()
    if mode != "verify":
        if write and (folder / RAW).exists():
            raise FileExistsError("Use refit for an existing archive")
        arc.tables(folder, arc.parallel(kernel.job, fc.keys(49), jobs), (RAW,), write)
        redraw(folder, jobs, write)
    outputs = analyze(folder)
    for name, raw in outputs.items():
        arc.write_or_check(folder / name, raw, write)
    if inputs() != snapshot:
        raise ValueError("Changed inputs")
    arc.manifest(49, folder, snapshot, (RAW, *REPLAY, *outputs), write)
    print("049", mode, "verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "refit", "verify"))
    cli.add_argument("--out", type=Path, default=Path("results/049"))
    cli.add_argument("--jobs", type=int, default=12)
    args = cli.parse_args()
    run(args.out, args.mode, args.jobs)
