"""Paired selection on a single training history, experiment 021 and shared utilities."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

from . import engines
from .noise import loss
from .worlds import WORLDS, generate

ALGORITHMS = ("catboost", "lightgbm")
CRITERIA = ("C", "Cpi", "residual")
KEYS = ("world", "rep", "engine", "profile", "size")


def curvature(v):
    energy = np.square(v).sum(axis=1).mean()
    c = np.square(np.diff(v, axis=1)).sum(axis=1).mean()
    null = 2 * (energy - np.square(v.sum(axis=1)).mean() / v.shape[1])
    return dict(energy=energy, C=c, Cpi=null, residual=c-null)


def training_stats(engine, model, X, y):
    if engine == "catboost":
        path = engines.prediction_path(engine, model, X)
        v = path.increments
        leaves = int(model.get_tree_leaf_counts().sum())
    else:
        # The text dump stores the learning-rate-adjusted values in leaf ID order.
        values = [np.fromstring(line[11:], sep=" ") for line in model.model_to_string().splitlines()
                  if line.startswith("leaf_value=")]
        ids = engines._leaf(engine, model, X)
        v = np.column_stack([a[b] for a, b in zip(values, ids.T, strict=True)])
        leaves = sum(map(len, values))
    z = engines.margin(engine, model, X)
    if v.shape != (len(y), 100) or not np.isfinite(z).all():
        raise ValueError("Invalid training path")
    np.testing.assert_allclose(v.sum(axis=1), z, atol=1e-9, rtol=0)
    return dict(fingerprint=sha256(z.astype("<f8").tobytes()).hexdigest(),
                leaves=leaves, train=loss(z, y).mean(), **curvature(v))


def unique(rows):
    first = {}
    for row in rows:
        first.setdefault(row["fingerprint"], row)
    return list(first.values())


def size_match(a, b):
    return 50 * abs(a["leaves"] - b["leaves"]) <= max(a["leaves"], b["leaves"])


def training_pairs(rows, tolerance):
    distinct = unique(rows)
    return [(a["start"], b["start"]) for i, a in enumerate(distinct)
            for b in distinct[i+1:] if abs(a["train"]-b["train"]) <= tolerance
            and size_match(a, b)]


def design(stage, n_rep, conditions):
    for world in WORLDS:
        for rep in range(n_rep):
            s = stage * 1_000_000 + WORLDS.index(world) * 10_000 + 100 * rep
            for engine, profile, size in conditions:
                yield (world, rep, engine, profile, size, s)


def estimate(rows, field, seed):
    rng = np.random.default_rng(seed)
    point, draws = {}, []
    for world in WORLDS:
        y = np.array([r[field] for r in rows if r["world"] == world and r[field] is not None])
        if not y.size:
            return None
        point[world] = y.mean()
        draws.append(y[rng.integers(len(y), size=(10000, len(y)))].mean(axis=1))
    low, high = np.quantile(np.mean(draws, axis=0), [.025, .975])
    return dict(mean=np.mean(list(point.values())), low=low, high=high, by_world=point)


def cohort(task, starts, plan, fit, *, validation=False, nested=False):
    world, rep, engine, profile, size, s = task
    train = generate(world, 3000 if nested else size, s)
    X, y = train.X[:size], train.y[:size]
    val = generate(world, 400, s+2) if validation else None
    rows, models = [], []
    for start in range(starts):
        model = fit(engine, X, y, s+10+start, profile)
        row = dict(zip(KEYS, task[:5]), start=start, seed=s+10+start,
                   **training_stats(engine, model, X, y))
        if val is not None:
            row["validation"] = loss(engines.margin(engine, model, val.X), val.y).mean()
        rows.append(row)
        models.append(model)
    # Decide before even constructing the test sample. Retain all test losses for replay.
    decision = plan(rows)
    test = generate(world, 3000, s+1)
    for row, model in zip(rows, models, strict=True):
        z = engines.margin(engine, model, test.X)
        row.update(test=loss(z, test.y).mean(), risk=loss(z, test.p).mean())
        if not all(np.isfinite(v) for v in row.values() if not isinstance(v, str)):
            raise ValueError("Nonfinite score")
    if decision != plan(rows):
        raise ValueError("Selection changed after scoring")
    return rows


def fit_default(engine, X, y, seed, profile):
    return engines.fit(engine, X, y, seed)


def match_both(rows):
    return {tol: training_pairs(rows, tol) for tol in (.0005, .0001)}


def simulate(task):
    return cohort(task, 32, match_both, fit_default)


def panel_info(rows):
    return {**{k: rows[0][k] for k in KEYS}, "unique": len(unique(rows))}


def contrasts(rows):
    for tol, pairs in match_both(rows).items():
        info = dict(panel_info(rows), tolerance=tol, pairs=len(pairs))
        for criteria in CRITERIA:
            for field in ("test", "risk", "train", "leaves", "C"):
                delta = [np.sign(rows[b][criteria] - rows[a][criteria]) *
                         (rows[a][field] - rows[b][field]) for a, b in pairs]
                info[f"{criteria}_{field}"] = np.mean(delta) if delta else None
        yield info


def summarize(panel):
    summary = {}
    for engine in ALGORITHMS:
        for tol in (.0005, .0001):
            rows = [r for r in panel if r["engine"] == engine and r["tolerance"] == tol]
            effects = {k: estimate(rows, k, 21001) for k in rows[0]
                       if k.startswith(("C_", "Cpi_", "residual_"))}
            summary[f"{engine}_{tol}"] = dict(covered=sum(r["pairs"] > 0 for r in rows),
                                              pairs=sum(r["pairs"] for r in rows),
                                              histories=len(rows), effects=effects)
    return dict(primary=summary["catboost_0.0005"]["effects"]["C_test"], groups=summary)


def csv_bytes(rows):
    from io import StringIO
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{k: v if k in ("world", "engine", "profile", "fingerprint")
                 else int(v) if k in ("rep", "size", "start", "seed", "leaves")
                 else float(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def digest(path):
    return sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def execute(stage, tasks, starts, worker, contrast, summary, modules, args):
    folder = args.out or Path(f"results/{stage:03d}")
    source = folder / "candidates.csv"
    tasks = list(tasks)
    if args.action == "run":
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError("Use an empty output directory")
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = [r for batch in pool.map(worker, tasks) for r in batch]
        source.write_bytes(csv_bytes(rows))
    else:
        rows = read_rows(source)
    if len(rows) != len(tasks) * starts:
        raise ValueError("Wrong number of candidates")
    panel = []
    for i, task in enumerate(tasks):
        group = rows[i*starts:(i+1)*starts]
        for j, r in enumerate(group):
            if (tuple(r[k] for k in KEYS) != task[:5] or r["start"] != j
                    or r["seed"] != task[-1]+10+j):
                raise ValueError("Unexpected candidate")
        panel.extend(contrast(group))
    output = summary(panel)
    output["min_unique"] = min(r["unique"] for r in panel)
    output["fits"] = len(rows)
    inputs = [f"research/protocols/{stage:03d}.md", "env/regularization/uv.lock",
              *(f"src/boostpaths/{m}.py" for m in ("engines", "noise", "paths", "worlds",
                                                   "selection", *modules))]
    pretty = lambda v: (json.dumps(v, indent=2, allow_nan=False) + "\n").encode()
    files = {"histories.csv": csv_bytes(panel), "summary.json": pretty(output)}
    meta = dict(inputs={name: digest(name) for name in inputs},
                files={k: sha256(v).hexdigest() for k, v in
                       {"candidates.csv": source.read_bytes(), **files}.items()})
    if args.action == "run":
        meta.update(python=platform.python_version(),
                    packages={p: version(p) for p in ("catboost", "lightgbm", "numpy")})
        files["manifest.json"] = pretty(meta)
        for k, v in files.items():
            (folder/k).write_bytes(v)
    else:
        saved = json.loads((folder/"manifest.json").read_bytes())
        if (any(saved[k] != v for k, v in meta.items())
                or any((folder/k).read_bytes() != v for k, v in files.items())):
            raise ValueError("Replay or checksum mismatch")
    print(output["fits"], "fits", output["primary"])


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["run", "verify"])
    cli.add_argument("--out", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    return cli


if __name__ == "__main__":
    execute(21, design(21, 32, [(a, "bounded", 1000) for a in ALGORITHMS]),
            32, simulate, contrasts, summarize, [], parser().parse_args())
