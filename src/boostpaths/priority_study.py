"""026. Compare historical, zero-centred and shuffled split penalties."""
import argparse
import csv
import hashlib
import io
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import cohorts, worlds
from .priority import EVENTS, MODES, fit

SOURCES = worlds.WORLDS + cohorts.DATASETS
BASE_GRID = ((8, 0.), (4, 0.), (8, .02), (8, .10))
PENALTIES = (0., .25, .5, 1.)


def loss(y, margins):
    value = np.mean(np.logaddexp(0., margins) - y * margins)
    if not np.isfinite(value):
        raise ValueError("Nonfinite Log Loss")
    return float(value)


def settings(mode, index):
    leaves, threshold = BASE_GRID[index] if mode == "standard" else BASE_GRID[0]
    return dict(mode=mode, leaves=leaves, min_gain=threshold,
                lam=0. if mode == "standard" else PENALTIES[index])


def tune(X, y, valid_X, valid_y, seed):
    """Share the exact uncharged model. Neither features nor labels of test enter."""
    models, validation, selected = {}, {}, {}
    for mode in MODES:
        losses = []
        for index in range(4):
            key = mode, index
            if mode != "standard" and index == 0:
                models[key] = models["standard", 0]
            else:
                audit = .5 if key == ("standard", 0) else None
                models[key] = fit(X, y, seed=seed+2, audit_lam=audit, **settings(*key))
            validation[key] = loss(valid_y, models[key].margin(valid_X))
            losses.append(validation[key])
        selected[mode] = int(np.argmin(losses))
    return models, validation, selected


def evaluate(model, X, y, test_X, test_y, test_p):
    _, steps = model.trace(X)
    margins = model.margin(test_X)
    metrics = dict(
        train=loss(y, steps.sum(axis=1)), test=loss(test_y, margins),
        expected=loss(test_p, margins) if test_p is not None else "",
        leaves_per_tree=float(1 + np.mean(np.sum(model.features >= 0, axis=1))),
        mean_max_depth=float(model.depths.max(axis=1).mean()),
        curvature=float(np.mean(np.sum(np.diff(steps, axis=1)**2, axis=1))),
    )
    return metrics, margins


def run_one(task):
    source, repeat, seed = task
    identity = dict(source=source, repeat=repeat, seed=seed)
    if source in worlds.WORLDS:
        dev = worlds.generate(source, 700, seed)
        X, y = dev.X[:550], dev.y[:550]
        valid_X, valid_y = dev.X[550:], dev.y[550:]
    else:
        data, labels = cohorts.load(source)
        perm = np.random.default_rng(seed).permutation(len(labels))
        if len(perm) < 850:
            raise ValueError("Public cohort too small")
        X, y = data[perm[:550]], labels[perm[:550]]
        valid_X, valid_y = data[perm[550:700]], labels[perm[550:700]]
    models, validation, selected = tune(X, y, valid_X, valid_y, seed)
    if source in worlds.WORLDS:
        test = worlds.generate(source, 2048, seed+1)
        test_X, test_y, test_p = test.X, test.y, test.p
    else:
        test_X, test_y, test_p = data[perm[700:850]], labels[perm[700:850]], None
    scores = [dict(identity, **settings(mode, index), index=index, validation=value,
                   selected=int(index == selected[mode]))
              for (mode, index), value in validation.items()]
    shadow = models["standard", 0].events.sum(axis=0)
    events = [dict(identity, mode=mode, **dict(zip(EVENTS, row.tolist(), strict=True)))
              for mode, row in zip(MODES[1:], shadow, strict=True)]
    metrics, predictions = [], []
    for policy in ("fixed", "tuned"):
        for mode in MODES:
            index = selected[mode] if policy == "tuned" else (0 if mode == "standard" else 2)
            row, pred = evaluate(models[mode, index], X, y, test_X, test_y, test_p)
            metrics.append(dict(identity, policy=policy, **settings(mode, index), index=index,
                                column=len(predictions), **row))
            predictions.append(pred)
    return dict(metrics=metrics, tuning=scores, events=events), np.array(predictions)


def primary_interval(effects, stage):
    """Paired, stratified bootstrap of independent histories within each world."""
    effects = np.asarray(effects, float)
    if effects.shape != (3, 48) or not np.isfinite(effects).all():
        raise ValueError("Expected 48 paired histories in each of three worlds")
    rng = np.random.default_rng(stage * 1_000_000 + 9999)
    sample = np.mean([rng.choice(row, size=(10000, 48)).mean(axis=1) for row in effects], axis=0)
    low, high = np.quantile(sample, [.025, .975])
    return dict(mean=float(effects.mean()), low=float(low), high=float(high),
                by_world=dict(zip(worlds.WORLDS, effects.mean(axis=1).tolist(), strict=True)),
                negative=int((effects < 0.).sum()), positive=int((effects > 0.).sum()))


def summarize(tables):
    rows = tables["metrics"]
    values = {(r["source"], r["repeat"], r["mode"]): r["expected"]
              for r in rows if r["policy"] == "fixed"}
    effects = [[values[w, r, "history"] - values[w, r, "zero"] for r in range(48)]
               for w in worlds.WORLDS]
    report = dict(primary=primary_interval(effects, 26), fits=13 * len(rows) // 8)
    for panel, sources, outcome in (("simulations", worlds.WORLDS, "expected"),
                                    ("public", cohorts.DATASETS, "test")):
        counts = {}
        for mode in MODES[1:]:
            events = [s for s in tables["events"] if s["source"] in sources and s["mode"] == mode]
            counts[mode] = {k: sum(s[k] for s in events) for k in EVENTS}
        panel_report = dict(events=counts)
        for policy in ("fixed", "tuned"):
            group = {}
            for mode in MODES:
                filtered = [s for s in rows if s["source"] in sources
                            and s["mode"] == mode and s["policy"] == policy]
                group[mode] = {
                    k: float(np.mean([s[k] for s in filtered]))
                    for k in dict.fromkeys((outcome, "test", "train", "leaves_per_tree",
                                            "mean_max_depth", "curvature"))
                }
                group[mode]["by_source"] = {
                    w: float(np.mean([s[outcome] for s in filtered if s["source"] == w]))
                    for w in sources}
                group[mode]["profiles"] = np.bincount(
                    [s["index"] for s in filtered], minlength=4).tolist()
            panel_report[policy] = group
        report[panel] = panel_report
    return report


def _csv(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def _json(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _inputs(stage):
    modules = ["worlds", "trajectory", "priority", "priority_study"]
    paths = [f"research/protocols/{stage:03d}.md", "env/regularization/uv.lock"]
    if stage == 26:
        modules.extend(("cohorts", "public"))
        paths.append("experiments/003.json")
    else:
        modules.append("priority_growth")
        paths.append("research/protocols/026.md")
    paths.extend(f"src/boostpaths/{name}.py" for name in modules)
    return {p: _digest(Path(p).read_bytes().replace(b"\r\n", b"\n")) for p in paths}


def execute(stage, worker, summary):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, default=Path(f"results/{stage:03d}"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    output = args.out
    inputs = _inputs(stage)
    if args.action == "run":
        output.mkdir(exist_ok=True, parents=True)
        if any(output.iterdir()):
            raise FileExistsError("Use an empty output directory")
        lock = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), inputs=inputs)
        (output / "protocol.lock.json").write_bytes(_json(lock))
    else:
        lock = json.loads((output / "protocol.lock.json").read_bytes())
        if inputs != lock["inputs"]:
            raise ValueError("Study inputs differ from the frozen files")

    sources = SOURCES if stage == 26 else worlds.WORLDS
    panels = {source: [] for source in sources}
    tables = {}
    tasks = [(source, r, stage * 1_000_000 + 10_000 * i + 10 * r)
             for i, source in enumerate(sources)
             for r in range(48 if source in worlds.WORLDS else 8)]
    with ProcessPoolExecutor(args.jobs) as pool:
        for task, (batch, logits) in zip(tasks, pool.map(worker, tasks), strict=True):
            panels[task[0]].append(logits)
            for name, rows in batch.items():
                tables.setdefault(name, []).extend(rows)
    if inputs != _inputs(stage):
        raise ValueError("Study inputs changed during execution")
    summary_data = summary(tables)
    files = {f"{name}.csv": _csv(rows) for name, rows in tables.items()}
    files["summary.json"] = _json(summary_data)
    files["protocol.lock.json"] = _json(lock)
    for source, array in panels.items():
        stream = io.BytesIO()
        np.savez_compressed(stream, logits=np.stack(array))
        files[f"{source}.npz"] = stream.getvalue()
    hashes = {name: _digest(data) for name, data in files.items()}
    if args.action == "run":
        manifest = dict(stage=stage, files=hashes, jobs=args.jobs,
                        finished_utc=datetime.now(timezone.utc).isoformat(),
                        python=platform.python_version(),
                        packages={p: version(p) for p in ("numpy", "scipy", "numba")})
        files["manifest.json"] = _json(manifest)
        for name, data in files.items():
            (output / name).write_bytes(data)
    else:
        manifest = json.loads((output / "manifest.json").read_bytes())
        if (hashes != manifest["files"]
                or any((output / k).read_bytes() != v for k, v in files.items())):
            raise ValueError("Checksum or full retraining mismatch")
    print(args.action, stage, summary_data["fits"], "fits", summary_data["primary"])


if __name__ == "__main__":
    execute(26, run_one, summarize)
