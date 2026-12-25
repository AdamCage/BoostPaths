"""050. Commit predictions of both absolute and relative scoring changes."""
import argparse
from pathlib import Path

from . import early_archive as arc, early_core as ec
from . import factorial_core as fc, factorial_forecast as ff, factorial_warning as warning

HORIZONS = ("h0", "near", "far", "joint", "concept")
TWINS = (("far", "joint"), ("h0", "concept"))


def inputs():
    return arc.inputs(50, (*ff.MODULES, "factorial_forecast", "factorial_warning", "factorial_alert"),
                      ("research/early-paths.md", "research/protocols/048.md",
                       "research/protocols/045.md"))


def job(key):
    past = fc.past(50, key)
    seed = fc.seed(50, key)
    t, u, a, n = fc.CELLS[0]
    [(train, tune, cal, fits)] = fc.variants(50, key, past)
    if (train, tune, cal) != (t, u, a):
        raise ValueError("Expected the small design")
    ident = ff.identity(key, (t, u, a), fits)
    new = ec.new_x(seed, blind=True)
    records = warning.forecast([fits[p] for p in ec.PROFILES],
                               fc.prefix(past["validation"], n),
                               [new[k] for k in ("test", *HORIZONS)], (seed + 40, seed + 41))
    return [dict(**ident, diag_n=n, horizon=h, **r) for h, r in zip(HORIZONS, records, strict=True)]


def read(folder):
    from .temporal_core import table
    rows = table(folder / ff.FROZEN[0])
    ff.lock(folder, 50, inputs(), rows, False)
    ff.check_blind(rows, fc.keys(50), HORIZONS, fc.CELLS[:1], TWINS)
    return rows


def run(folder, mode, jobs):
    snapshot = inputs()
    if mode != "verify":
        write = mode == "seal"
        if write and any((folder / f).exists() for f in ff.FROZEN):
            raise FileExistsError("Use a fresh folder")
        rows = [r for batch in arc.parallel(job, fc.keys(50), jobs) for r in batch]
        ff.check_blind(rows, fc.keys(50), HORIZONS, fc.CELLS[:1], TWINS)
        if snapshot != inputs():
            raise ValueError("Forecast inputs changed")
        ff.lock(folder, 50, snapshot, rows, write)
    print("050", mode, "verified", len(read(folder)), "forecast pairs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("seal", "refit", "verify"))
    cli.add_argument("--out", type=Path, default=Path("results/050"))
    cli.add_argument("--jobs", type=int, default=12)
    args = cli.parse_args()
    run(args.out, args.mode, args.jobs)
