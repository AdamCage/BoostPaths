"""031 evaluation on independent histories, conditional on the frozen calibration."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import io
import json
import platform

import numpy as np

from . import worlds
from .priority import EVENTS
from .priority_study import _csv, _json, evaluate
from .random_priority import MODES, RANDOM, fit
from .random_priority_calibration import check, count, parser, sources

PAIRS = (("shuffle", "gaussian"), ("shuffle", "moment"), ("shuffle", "mean"),
         ("shuffle", "zero"), ("shuffle", "history"), ("shuffle", "standard"),
         ("gaussian", "zero"), ("gaussian", "standard"), ("zero", "standard"),
         ("moment", "mean"), ("mean", "zero"))
METRICS = ("expected", "test", "train", "leaves_per_tree", "mean_max_depth", "curvature")


def run_one(task):
    world, repeat, s, k = task
    train = worlds.generate(world, 550, s)
    test = worlds.generate(world, 2048, s+1)
    identity = dict(world=world, repeat=repeat, data_seed=s)
    rows, events, histories, predictions = [], [], [], []
    for mode in MODES:
        group = []
        for seed in (range(s+2, s+6) if mode in RANDOM else (s+2,)):
            keys = dict(identity, mode=mode, seed=seed)
            settings = dict(mode=mode, seed=seed, lam=0. if mode == "standard" else .5, k=k)
            model = fit(train.X, train.y, **settings)
            metrics, pred = evaluate(model, train.X, train.y, test.X, test.y, test.p)
            if not np.isfinite(list(metrics.values())).all() or not np.isfinite(pred).all():
                raise ValueError("Nonfinite metric or test prediction")
            rows.append(dict(keys, column=len(predictions), **metrics))
            predictions.append(pred)
            group.append(metrics)
            if mode != "standard":
                audited = fit(train.X, train.y, audit=True, **settings)
                events.append(dict(keys, **count(audited)))
        means = {metric: float(np.mean([m[metric] for m in group])) for metric in METRICS}
        sd = float(np.std([m["expected"] for m in group], ddof=1)) if len(group) > 1 else 0.
        histories.append(dict(identity, mode=mode, n_seeds=len(group), seed_sd=sd, **means))
    return dict(metrics=rows, histories=histories, events=events), np.array(predictions)


def summarize(tables):
    by_mode, averages, contrasts = {}, {}, {}
    for mode in MODES:
        data = [s for s in tables["histories"] if s["mode"] == mode]
        if len(data) != 192:
            raise ValueError("Missing or repeated histories")
        averages[mode] = {field: float(np.mean([s[field] for s in data]))
                          for field in (*METRICS, "seed_sd")}
        by_mode[mode] = np.array([s["expected"] for s in data]).reshape(3, 64)
        if mode == "standard":
            continue
        audits = [s for s in tables["events"] if s["mode"] == mode]
        if len(audits) != (768 if mode in RANDOM else 192):
            raise ValueError("Incomplete decision audit")
        counts = {e: sum(s[e] for s in audits) for e in EVENTS}
        total = sum(counts.values())
        averages[mode].update(events=counts, total=total,
                              rate=(total - counts["same"]) / total)
    draws = np.random.default_rng(31_009_999).integers(64, size=(3, 10000, 64))
    for a, b in PAIRS:
        d = by_mode[a] - by_mode[b]
        sample = d[np.arange(3)[:, None, None], draws].mean(axis=(0, 2))
        low, high = np.quantile(sample, [.025, .975])
        contrasts[f"{a}_minus_{b}"] = dict(
            mean=float(d.mean()), low=float(low), high=float(high),
            wins=int((d < 0.).sum()), losses=int((d > 0.).sum()),
            by_world=dict(zip(worlds.WORLDS, d.mean(axis=1).tolist(), strict=True)))
    return dict(fits=len(tables["metrics"]), audits=len(tables["events"]),
                primary="shuffle_minus_gaussian", contrasts=contrasts, methods=averages)


def evaluate_panel(jobs, k):
    tasks = [(w, r, 31_100_000 + i*10_000 + 10*r, k)
             for i, w in enumerate(worlds.WORLDS) for r in range(64)]
    tables = {}
    panels = {world: [] for world in worlds.WORLDS}
    with ProcessPoolExecutor(jobs) as pool:
        for task, (batch, logits) in zip(tasks, pool.map(run_one, tasks), strict=True):
            if logits.shape != (16, 2048):
                raise ValueError("Missing or repeated models")
            panels[task[0]].append(logits)
            for name, rows in batch.items():
                tables.setdefault(name, []).extend(rows)
    summary = summarize(tables)
    files = {f"{name}.csv": _csv(rows) for name, rows in tables.items()}
    files["summary.json"] = _json(summary)
    for source, array in panels.items():
        stream = io.BytesIO()
        np.savez_compressed(stream, logits=np.stack(array))
        files[f"{source}.npz"] = stream.getvalue()
    return files


def inputs(folder):
    snapshot = sources(("random_priority_study",))
    for name in ("calibration.lock.json", "calibration.csv", "calibration.json"):
        snapshot[name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    return snapshot


def execute(args):
    folder = args.out
    verify = args.action == "verify"
    calibration = check(folder, args.jobs if verify else None)
    snapshot = inputs(folder)
    if verify:
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if snapshot != manifest["inputs"]:
            raise ValueError("Changed evaluation inputs")
    else:
        if {p.name for p in folder.iterdir()} != {
                "calibration.lock.json", "calibration.csv", "calibration.json"}:
            raise FileExistsError("Use a folder with only the frozen calibration")
        manifest = dict(inputs=snapshot, started_utc=datetime.now(timezone.utc).isoformat(),
                        jobs=args.jobs, python=platform.python_version(),
                        packages={p: version(p) for p in ("numpy", "numba", "scipy")})
    files = evaluate_panel(args.jobs, calibration["k"])
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    if inputs(folder) != snapshot:
        raise ValueError("Evaluation inputs changed during execution")
    if verify:
        if (hashes != manifest["files"]
                or any((folder / k).read_bytes() != v for k, v in files.items())):
            raise ValueError("Checksum or full retraining mismatch")
    else:
        manifest.update(finished_utc=datetime.now(timezone.utc).isoformat(), files=hashes)
        files["manifest.json"] = _json(manifest)
        for name, data in files.items():
            (folder / name).write_bytes(data)
    results = json.loads(files["summary.json"])
    print(args.action, calibration["k"], results["fits"],
          results["contrasts"][results["primary"]])


if __name__ == "__main__":
    execute(parser().parse_args())
