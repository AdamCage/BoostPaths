"""047. Replay the locked models and only then generate their labels for assessment."""
import argparse
from pathlib import Path

from . import early_archive as arc, early_core as ec, early_small as small
from . import early_small_forecast as frozen, temporal_core as c

FILES = ("metrics.csv.gz", "gaps.csv.gz", "targets.csv")
PERIODS = ("train", "within", "validation", "test", *small.HORIZONS, "audit")


def read(folder):
    forecasts = frozen.check(folder)
    targets = c.table(folder / FILES[2])
    paired = []
    check = ("world", "rep", "mode", "n", "horizon", *ec.PROFILES, "test_x", "target_x")
    for f, r in zip(forecasts, targets, strict=True):
        if any(f[k] != r[k] for k in check):
            raise ValueError("Model or data changed between forecast and reveal")
        paired.append({**f, **r})
    metrics, gaps = {}, {}
    for filename, field, periods, dest in ((FILES[0], "period", PERIODS, metrics),
                                           (FILES[1], "horizon", small.HORIZONS, gaps)):
        for row in c.table(folder / filename):
            k = (*frozen.key(row), row["profile"], row[field])
            if k in dest:
                raise ValueError(f"Duplicated record {k}")
            dest[k] = row
        if set(dest) != {(*u, p, k) for u in small.keys() for p in ec.PROFILES for k in periods}:
            raise ValueError(f"Incomplete panel in {filename}")
    for r in paired:
        key, h = frozen.key(r), r["horizon"]
        for source, field in (("expected", "risk"), ("observed", "loss")):
            values = []
            for period in ("test", h):
                a, b = [float(metrics[*key, p, period][field]) for p in ec.PROFILES]
                values.append(a - b)
            if values != [float(r[source + suffix]) for suffix in ("_test", "_holdout")] or (
                    values[1] - values[0] != float(r[source])):
                raise ValueError("Target reconstruction failed")
    return paired, metrics, gaps


def run(folder, mode, jobs):
    snapshot = frozen.inputs()
    frozen.check(folder)
    if mode != "verify":
        write = mode == "reveal"
        if write and any((folder / f).exists() for f in FILES):
            raise FileExistsError("Use refit for an existing archive")
        batches = arc.parallel(small.reveal, small.keys(), jobs)
        if frozen.inputs() != snapshot:
            raise ValueError("Inputs changed during replay")
        arc.tables(folder, batches, FILES, write)
    print("047", mode, "verified", len(read(folder)[0]), "outcomes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("reveal", "refit", "verify"))
    cli.add_argument("--out", type=Path, default=Path("results/047"))
    cli.add_argument("--jobs", type=int, default=12)
    args = cli.parse_args()
    run(args.out, args.mode, args.jobs)
