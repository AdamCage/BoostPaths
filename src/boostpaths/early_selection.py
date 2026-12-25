"""044. Freeze all start choices before generating outcomes on panel 3."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

from . import early_core as ec, early_selection_stats as stats, temporal_core as c

PILOT = Path("results/043")
FROZEN = ("training.csv.gz", "models.json", "predictions.csv.gz", "choices.csv")
FILES = (*FROZEN, "freeze.json", "periods.csv.gz", "means.csv", "contrasts.csv", "summary.json")


def inputs():
    files = ("research/protocols/044.md", "research/early-plan.md", "research/temporal-metrics.md",
             "env/regularization/uv.lock", "results/043/pilot.csv", "results/043/pilot.json",
             *(f"src/boostpaths/{m}.py" for m in ("early_selection", "early_selection_stats",
                 "early_core", "temporal_core", "temporal_metrics")))
    return {f: c.digest(f) for f in files}


def pilot():
    info = json.loads((PILOT / "pilot.json").read_bytes())
    if info != ec.pilot_rule(c.table(PILOT / "pilot.csv")):
        raise ValueError("Invalid 043 pilot")
    return info


def features(candidate, blocks):
    train = blocks["train"]
    v, leaves = c.trace(candidate.model, train.X, candidate.trees)
    first = candidate.model.dump_model(num_iteration=1)["tree_info"][0]["num_leaves"]
    shape = c.complexity(v[:, 1:]) if v.shape[1] > 1 else dict(C=0., A=0., energy=0.)
    z = {p: candidate.z(blocks[p].X) for p in ("train", "validation")}
    scores = {p: c.score(blocks[p].y, values) for p, values in z.items()}
    return dict(start=candidate.start, tune=candidate.val, fingerprint=candidate.fingerprint(),
                trees=candidate.trees, leaves=leaves, first_single=int(first == 1),
                train_range=float(np.ptp(z["train"])),
                energy=shape["energy"], A=shape["A"], C=shape["C"],
                train=scores["train"]["loss"], train_auc=scores["train"]["auc"],
                validation=scores["validation"]["loss"], validation_auc=scores["validation"]["auc"])


def describe(job):
    panel, world, rep = job
    seed = ec.seed_for(panel, world, rep)
    blocks = ec.past(world, seed)
    fits = ec.fit(blocks, seed)
    # Panel 2 supplies historical training targets. Never draw panel 3 futures here.
    past_outcomes = ec.futures(world, seed) if panel == 2 else None
    rows = []
    for profile in ec.PROFILES:
        for item in fits[profile]:
            row = dict(world=world, rep=rep, profile=profile,
                       conservative=int(profile == "conservative"), **features(item, blocks))
            if past_outcomes is not None:
                for period in ("test", "far"):
                    b = past_outcomes[period]
                    row[period] = ec.binary_loss(b.y, item.z(b.X))
            rows.append(row)
    return rows


def evaluate(job):
    world, rep, selected = job
    seed = ec.seed_for(3, world, rep)
    blocks = ec.past(world, seed)
    models = []
    for row in selected:
        item = ec.candidate(blocks, row["profile"], seed, row["start"])
        if item.fingerprint() != row["fingerprint"] or item.val != row["tune"]:
            raise ValueError("Selected model differs from its frozen fingerprint")
        models.append(item)
    blocks.update(ec.futures(world, seed))
    records = []
    for row, item in zip(selected, models, strict=True):
        for p in (*c.PERIODS, *ec.FUTURES):
            block = blocks[p]
            z = item.z(block.X)
            scores = c.score(block.y, z)
            if p in ("train", "validation") and (row[p] != scores["loss"]
                                                 or row[p + "_auc"] != scores["auc"]):
                raise ValueError("Historical scores changed")
            records.append(dict(world=world, rep=rep, profile=row["profile"], start=item.start,
                                period=p, constant=int(np.ptp(z) <= 1e-12), **scores))
    return records


def _read(path):
    strings = {"world", "profile", "period", "fingerprint"}
    ints = {"rep", "start", "conservative", "first_single", "leaves", "trees", "constant"}
    return [{k: v if k in strings else int(v) if k in ints else float(v)
             for k, v in r.items()} for r in c.table(path)]


def _hashes(folder, files):
    return {f: c.digest(folder / f, True) for f in files}


def _store(folder, tables, check):
    for name, data in tables.items():
        file = folder / name
        if check:
            if file.read_bytes() != data:
                raise ValueError(f"{name} differs from reconstruction")
        else:
            with file.open("xb") as stream:
                stream.write(data)


def _parallel(worker, tasks, jobs):
    rows = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, batch in enumerate(pool.map(worker, tasks), 1):
            rows.extend(batch)
            if i % 24 == 0 or i == len(tasks):
                print(worker.__name__, i, "/", len(tasks), flush=True)
    return rows


def _freeze(folder, reps, jobs, snapshot, check):
    tasks = [(p, w, r) for p, n in ((2, stats.TRAIN_REPS), (3, reps))
             for w in ec.WORLDS for r in range(n)]
    rows = _parallel(describe, tasks, jobs)
    n = len(ec.WORLDS) * stats.TRAIN_REPS * len(ec.PROFILES) * 8
    train, candidates = rows[:n], rows[n:]
    _, files = stats.select(train, candidates, reps)
    if inputs() != snapshot:
        raise ValueError("Inputs changed during selection")
    _store(folder, {"training.csv.gz": c.packed(train), **files}, check)
    if not check:
        freeze = dict(stage=44, inputs=snapshot, jobs=jobs, files=_hashes(folder, FROZEN))
        _store(folder, {"freeze.json": c.encode(freeze)}, False)


def _decisions(folder, reps, snapshot):
    freeze = json.loads((folder / "freeze.json").read_bytes())
    if (freeze["stage"] != 44 or freeze["inputs"] != snapshot
            or freeze["files"] != _hashes(folder, FROZEN)):
        raise ValueError("Frozen selection or inputs changed")
    train = _read(folder / "training.csv.gz")
    candidates = _read(folder / "predictions.csv.gz")
    for r in candidates:
        del r["pred_base"], r["pred_C"]
    choices, files = stats.select(train, candidates, reps)
    _store(folder, files, True)
    selected = {(w, i): [] for w in ec.WORLDS for i in range(reps)}
    for j, choice in enumerate(choices):
        for i in sorted({choice[m] for m in stats.METHODS}):
            selected[choice["world"], choice["rep"]].append(candidates[8*j + i])
    return choices, [(w, i, group) for (w, i), group in selected.items()]


def _manifest(folder, snapshot, jobs, info):
    if inputs() != snapshot:
        raise ValueError("Inputs changed during evaluation")
    files = FILES if info["continue44"] else ("summary.json",)
    record = dict(stage=44, inputs=snapshot, jobs=jobs, python=platform.python_version(),
                  packages={p: version(p) for p in ("lightgbm", "numpy", "scipy")},
                  files=_hashes(folder, files))
    _store(folder, {"manifest.json": c.encode(record)}, False)


def run(action, folder, jobs):
    snapshot, info = inputs(), pilot()
    reps = info["reps"]
    check = action in ("verify", "refit")
    if action == "select":
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError("Use an empty archive directory")
    if check:
        record = json.loads((folder / "manifest.json").read_bytes())
        files = FILES if info["continue44"] else ("summary.json",)
        if (record["stage"] != 44 or record["inputs"] != snapshot
                or record["files"] != _hashes(folder, files)):
            raise ValueError("Manifest mismatch")
    if not info["continue44"]:
        summary = dict(continue44=False, reserve=info["reserve"], threshold=.00025, histories=0)
        _store(folder, {"summary.json": c.encode(summary)}, check)
        if not check:
            _manifest(folder, snapshot, jobs, info)
        print("Pilot reserve below threshold. No selection panel run.")
        return
    if action in ("select", "refit"):
        _freeze(folder, reps, jobs, snapshot, check)
    choices, tasks = _decisions(folder, reps, snapshot)
    if action == "select":
        print("Decisions fixed.", c.digest(folder / "choices.csv", True))
        return
    if action == "verify":
        periods = _read(folder / "periods.csv.gz")
    else:
        periods = _parallel(evaluate, tasks, jobs)
        _store(folder, {"periods.csv.gz": c.packed(periods)}, check)
    _store(folder, stats.summarize(periods, choices, reps), check)
    if not check:
        _manifest(folder, snapshot, jobs, info)
    print("044", action, "complete.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "evaluate", "verify", "refit"))
    parser.add_argument("--out", type=Path, default=Path("results/044"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    run(args.action, args.out, args.jobs)


if __name__ == "__main__":
    main()
