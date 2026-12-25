"""031 calibration. No test sets, model scores, or held-out labels enter here."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from . import worlds
from .priority import EVENTS
from .priority_study import _csv, _json
from .random_priority import GRID, fit


def sources(names):
    files = ["research/protocols/031.md", "research/protocols/026.md", "env/regularization/uv.lock",
             *(f"src/boostpaths/{m}.py" for m in ("worlds", "trajectory", "priority",
                                                  "priority_study", "random_priority",
                                                  "random_priority_calibration", *names))]
    return {f: hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in files}


def count(model):
    totals = model.events[:, 0, :].sum(axis=0)
    if totals.sum() != (model.features[1:] >= 0).sum():
        raise ValueError("Missing or repeated audit events")
    return dict(zip(EVENTS, totals.tolist(), strict=True))


def audit_grid(task):
    world, repeat, s = task
    train = worlds.generate(world, 550, s)
    rows = []
    for seed in range(s+1, s+5):
        baseline = None
        for k in (None, *GRID):
            mode = "shuffle" if k is None else "gaussian"
            model = fit(train.X, train.y, mode=mode, seed=seed, lam=.5, k=k, audit=True)
            if baseline is None:
                baseline = model
            elif (not np.array_equal(model.features, baseline.features)
                    or not np.array_equal(model.borders, baseline.borders)
                    or not np.array_equal(model.values, baseline.values)):
                raise ValueError("Audits followed different trees")
            rows.append(dict(world=world, repeat=repeat, data_seed=s, seed=seed,
                             mode=mode, k="" if k is None else k, **count(model)))
    return rows


def choose(rows):
    grid = []
    for k in ("", *GRID):
        group = [s for s in rows if s["k"] == k]
        if len(group) != 3 * 12 * 4:
            raise ValueError("Incomplete calibration")
        counts = {event: sum(r[event] for r in group) for event in EVENTS}
        total = sum(counts.values())
        changed = total - counts["same"]
        grid.append(dict(k=k, **counts, total=total, changed=changed, rate=changed / total))
    target, candidates = grid[0], grid[1:]
    if any(v["total"] != target["total"] for v in candidates):
        raise ValueError("Mismatched calibration denominators")
    # Identical denominators. Compare integer distances to keep ties exact.
    best = min(candidates, key=lambda v: (abs(v["changed"] - target["changed"]), v["k"]))
    return dict(k=best["k"], target=target, matched=best, grid=candidates,
                audits=len(rows), histories=36)


def compute(jobs):
    tasks = [(w, r, 31_000_000 + i*10_000 + 10*r)
             for i, w in enumerate(worlds.WORLDS) for r in range(12)]
    with ProcessPoolExecutor(jobs) as pool:
        rows = [s for group in pool.map(audit_grid, tasks) for s in group]
    return {"calibration.csv": _csv(rows), "calibration.json": _json(choose(rows))}


def check(folder, jobs=None):
    manifest = json.loads((folder / "calibration.lock.json").read_bytes())
    if manifest["inputs"] != sources(()) or set(manifest["files"]) != {
            "calibration.csv", "calibration.json"}:
        raise ValueError("Calibration inputs changed")
    for name, digest in manifest["files"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Calibration checksum mismatch")
    if jobs is not None:
        for name, contents in compute(jobs).items():
            if (folder / name).read_bytes() != contents:
                raise ValueError("Calibration replay failed")
    return json.loads((folder / "calibration.json").read_bytes())


def calibrate(folder, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise FileExistsError("Use an empty output directory")
    inputs = sources(())
    files = compute(jobs)
    if inputs != sources(()):
        raise ValueError("Inputs changed during calibration")
    for name, data in files.items():
        (folder / name).write_bytes(data)
    lock = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), inputs=inputs, jobs=jobs,
                files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    (folder / "calibration.lock.json").write_bytes(_json(lock))


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "verify"))
    cli.add_argument("--out", type=Path, default=Path("results/031"))
    cli.add_argument("--jobs", type=int, default=6)
    return cli


if __name__ == "__main__":
    args = parser().parse_args()
    if args.action == "run":
        calibrate(args.out, args.jobs)
    result = check(args.out, args.jobs if args.action == "verify" else None)
    print(result["k"], result["target"], result["matched"])
