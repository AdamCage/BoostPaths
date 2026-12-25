"""048. Factorial effects on the added value of tree order."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from . import early_archive as arc, early_core as ec, early_scoring as scoring
from . import factorial_core as fc, factorial_forecast as frozen, factorial_reveal as reveal
from . import factorial_stats as stats, temporal_core as c

METHODS = ("base", "order", "shuffle", "base_strong", "order_strong", "plugin", "zero")


def comparisons(gain):
    # Rows are the original sample, then paired bootstrap replicates. Columns are cells.
    x = gain.reshape(-1, 2, 2, 2, 2)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite RMSE contrast")
    def difference(factors):
        v = x
        for j in sorted(factors, reverse=True):
            v = np.take(v, 0, axis=j+1) - np.take(v, 1, axis=j+1)
        return v.reshape(len(x), -1).mean(axis=1)
    primary = [stats.contrast("small", gain[:, 0], 6),
               stats.contrast("small_minus_large", gain[:, 0] - gain[:, -1], 6)]
    for i, label in enumerate(frozen.FACTORS):
        primary.append(stats.contrast(label, difference([i]), 6))
    secondary = []
    for i, j in combinations(range(4), 2):
        label = f"{frozen.FACTORS[i]} x {frozen.FACTORS[j]}"
        secondary.append(stats.contrast(label, difference([i, j]), 1))
    for i, label in enumerate(frozen.FACTORS):
        secondary.append(stats.contrast("small_except_" + label,
                                        gain[:, 0] - gain[:, 2**(3-i)], 1))
    return primary, secondary


def analyze(folder):
    panel, scores = reveal.read(folder)
    groups = defaultdict(list)
    for r in panel:
        groups[(*frozen.key_of(r)[2:], r["horizon"])].append(r)
    ids = stats.weights(48)
    errors, changes, contrasts = [], [], []
    primary = None
    for h in frozen.HORIZONS:
        for source in ("expected", "observed"):
            mse = {}
            for cell in fc.CELLS:
                rows = groups[(*cell, h)]
                if [frozen.key_of(r)[:2] for r in rows] != fc.keys(48):
                    raise ValueError("Invalid history order")
                unit = dict(zip(frozen.FACTORS, cell, strict=True))
                for world in ("all", *ec.WORLDS):
                    part = rows if world == "all" else [r for r in rows if r["world"] == world]
                    for method in METHODS:
                        record, squared = scoring.errors(part, source, method)
                        errors.append(dict(**unit, horizon=h, source=source, world=world,
                                           method=method, histories=len(part), **record))
                        if world == "all":
                            mse[cell, method] = squared
            def rms(method):
                return np.sqrt(ids @ np.column_stack([mse[c, method] for c in fc.CELLS]))
            b, o = rms("base"), rms("order")
            gain = b - o
            for j, cell in enumerate(fc.CELLS):
                lo, hi = np.quantile(gain[1:, j], [.025, .975])
                wins = np.sum(mse[cell, "base"] > mse[cell, "order"])
                unit = dict(zip(frozen.FACTORS, cell, strict=True))
                changes.append(dict(**unit, horizon=h, source=source, base=b[0, j],
                                    order=o[0, j], gain=gain[0, j], relative=gain[0, j]/b[0, j],
                                    low=lo, high=hi, wins=wins))
            tests, other = comparisons(gain)
            if h == "far" and source == "expected":
                primary = tests
            for rows, kind in ((tests, "factorial"), (other, "conditional")):
                contrasts.extend(dict(horizon=h, source=source, kind=kind, **t) for t in rows)
    summary = dict(histories=len(fc.keys(48)), designs=len(fc.CELLS),
                   fits=32 * len(fc.keys(48)), forecasts=len(panel), primary=primary)
    tables = {"means.csv": stats.means(scores, 48, frozen.HORIZONS), "errors.csv": errors,
              "gains.csv": changes, "contrasts.csv": contrasts}
    return {**{k: c.csv_bytes(rows) for k, rows in tables.items()},
            "summary.json": c.encode(summary)}


def run(folder, mode):
    modules = ("factorial_effects", "factorial_reveal", "factorial_stats",
               "early_scoring", "early_forecast")
    snapshot = {**frozen.inputs(), **arc.inputs(48, modules)}
    result = analyze(folder)
    write = mode == "analyze"
    for name, data in result.items():
        arc.write_or_check(folder / name, data, write)
    arc.manifest(48, folder, snapshot, (*frozen.FROZEN, *reveal.FILES, *result), write)
    print("048", mode, "verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("analyze", "verify"))
    cli.add_argument("--out", type=Path, default=Path("results/048"))
    args = cli.parse_args()
    run(args.out, args.mode)
