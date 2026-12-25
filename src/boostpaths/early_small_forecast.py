"""047. Commit the forecasts for all eight sample designs before revealing any targets."""
import argparse
from hashlib import sha256
from pathlib import Path

from . import early_archive as arc, early_small as small, temporal_core as c

FROZEN = ("forecasts.csv", "freeze.json")


def inputs():
    return arc.inputs(47, ("early_paths", "early_diagnostics", "early_small", "early_small_forecast"),
                      ("research/early-paths.md", "research/protocols/045.md",
                       "research/protocols/043.md"))


def key(row):
    return row["world"], int(row["rep"]), row["mode"], int(row["n"])


def validate(records):
    by_history = {}
    seen = set()
    for i, unit in enumerate(small.keys()):
        start = i * len(small.HORIZONS)
        group = records[start:start + len(small.HORIZONS)]
        if (tuple(r["horizon"] for r in group) != small.HORIZONS
                or any(key(r) != unit for r in group)):
            raise ValueError(f"Incorrect forecast calendar {unit}")
        world, rep, mode, n = unit
        sizes = (n // 2, 3 * n // 20) if mode == "budget" else (n, 1200)
        if any((int(r["train_n"]), int(r["diagnostic_n"])) != sizes for r in group):
            raise ValueError("Wrong historical sample sizes")
        if {**group[1], "horizon": "joint"} != group[2]:
            raise ValueError("Unequal forecasts given identical X")
        if len({(r["free"], r["conservative"], r["test_x"]) for r in group}) != 1:
            raise ValueError("Unpaired horizons")
        batch = (group[0]["test_x"], *(r["target_x"] for r in group))
        if by_history.setdefault((world, rep), batch) != batch:
            raise ValueError("Unpaired cohorts across sample sizes")
        seen.add(batch)
    if len(records) != len(small.keys()) * len(small.HORIZONS) or len(seen) != 96:
        raise ValueError("Incomplete panel or duplicated future cohort")


def metadata(snapshot, data):
    return dict(inputs=snapshot, histories=96, designs=len(small.keys()),
                files={"forecasts.csv": sha256(data).hexdigest()})


def check(folder):
    data = (folder / FROZEN[0]).read_bytes()
    arc.write_or_check(folder / FROZEN[1], c.encode(metadata(inputs(), data)), False)
    rows = c.table(folder / FROZEN[0])
    validate(rows)
    return rows


def run(folder, mode, jobs):
    snapshot = inputs()
    if mode != "verify":
        write = mode == "seal"
        if write and any((folder / f).exists() for f in FROZEN):
            raise FileExistsError("A ledger already exists here")
        rows = [r for batch in arc.parallel(small.predict, small.keys(), jobs) for r in batch[0]]
        validate(rows)
        if inputs() != snapshot:
            raise ValueError("Forecast inputs changed")
        data = c.csv_bytes(rows)
        arc.write_or_check(folder / FROZEN[0], data, write)
        arc.write_or_check(folder / FROZEN[1], c.encode(metadata(snapshot, data)), write)
    print("047", mode, len(check(folder)), c.digest(folder / FROZEN[0], True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("seal", "refit", "verify"))
    cli.add_argument("--out", type=Path, default=Path("results/047"))
    cli.add_argument("--jobs", type=int, default=12)
    args = cli.parse_args()
    run(args.out, args.mode, args.jobs)
