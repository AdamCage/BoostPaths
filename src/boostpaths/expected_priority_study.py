"""032. Compare random and analytically averaged split charges."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform

import numpy as np

from . import expected_priority, random_priority, worlds
from .priority import EVENTS
from .priority_study import _csv, _json, evaluate
from .random_priority_calibration import check, sources

MODES = ("standard", "zero", "shuffle", "gaussian", "expected")
EVENT_PAIRS = ("standard_expected", "standard_gaussian", "expected_gaussian")
PAIRS = (("gaussian", "expected"), ("gaussian", "zero"), ("expected", "zero"),
         ("gaussian", "standard"), ("expected", "standard"), ("zero", "standard"),
         ("gaussian", "shuffle"), ("expected", "shuffle"))


def run_one(task):
    world, repeat, s = task
    train = worlds.generate(world, 550, s)
    test = worlds.generate(world, 2048, s+1)
    identity = dict(world=world, repeat=repeat, data_seed=s)
    rows, events, predictions = [], [], []
    means = {}
    for mode in MODES:
        losses = []
        n = 4 if mode in ("gaussian", "shuffle") else 1
        for seed in range(s+2, s+2+n):
            if mode == "expected":
                model = expected_priority.fit(train.X, train.y)
            else:
                model = random_priority.fit(train.X, train.y, mode=mode, seed=seed, k=.5,
                                            lam=0. if mode == "standard" else .5)
            if mode == "standard":
                ordinary = model
            metrics, pred = evaluate(model, train.X, train.y, test.X, test.y, test.p)
            if not np.isfinite(list(metrics.values())).all() or not np.isfinite(pred).all():
                raise ValueError("Nonfinite metric or test prediction")
            rows.append(dict(identity, mode=mode, seed=seed, column=len(predictions), **metrics))
            predictions.append(pred)
            losses.append(metrics["expected"])
            if mode == "expected":
                finer = expected_priority.fit(train.X, train.y, resolution=8192)
                fine_metrics, fine_pred = evaluate(finer, train.X, train.y, test.X, test.y, test.p)
                match = all(np.array_equal(getattr(model, k), getattr(finer, k))
                            for k in ("features", "borders", "children"))
                precision = dict(identity, same_structure=int(match),
                                 max_logit_delta=float(np.max(np.abs(fine_pred - pred))),
                                 loss_delta=fine_metrics["expected"] - metrics["expected"])
        means[mode] = float(np.mean(losses))
    for seed in range(s+2, s+6):
        shadow = expected_priority.fit(train.X, train.y, seed=seed, audit=True)
        if (not np.array_equal(shadow.features, ordinary.features)
                or not np.array_equal(shadow.borders, ordinary.borders)
                or not np.array_equal(shadow.values, ordinary.values)):
            raise ValueError("Audits differ from ordinary training")
        for pair, totals in zip(EVENT_PAIRS, shadow.events.sum(axis=0), strict=True):
            if totals.sum() != (ordinary.features[1:] >= 0).sum():
                raise ValueError("Missing or repeated audit events")
            events.append(dict(identity, seed=seed, pair=pair,
                               **dict(zip(EVENTS, totals.tolist(), strict=True))))
    return dict(metrics=rows, histories=[dict(identity, **means)], events=events,
                precision=[precision]), np.array(predictions)


def summarize(tables):
    contrasts, averages, audits = {}, {}, {}
    for mode in MODES:
        group = [s for s in tables["metrics"] if s["mode"] == mode]
        if len(group) != (768 if mode in ("shuffle", "gaussian") else 192):
            raise ValueError("Incomplete fits")
        averages[mode] = {field: float(np.mean([s[field] for s in group]))
                          for field in ("train", "expected", "test", "leaves_per_tree",
                                        "mean_max_depth", "curvature")}
    for pair in EVENT_PAIRS:
        group = [s for s in tables["events"] if s["pair"] == pair]
        if len(group) != 768:
            raise ValueError("Incomplete audits")
        counts = {field: sum(s[field] for s in group) for field in EVENTS}
        total = sum(counts.values())
        audits[pair] = dict(events=counts, total=total, rate=(total-counts["same"]) / total)
    draws = np.random.default_rng(32_009_999).integers(64, size=(3, 10000, 64))
    for a, b in PAIRS:
        d = np.array([s[a] - s[b] for s in tables["histories"]]).reshape(3, 64)
        sample = d[np.arange(3)[:, None, None], draws].mean(axis=(0, 2))
        low, high = np.quantile(sample, [.025, .975])
        contrasts[f"{a}_minus_{b}"] = dict(
            mean=float(d.mean()), low=float(low), high=float(high),
            wins=int((d < 0.).sum()), losses=int((d > 0.).sum()),
            by_world=dict(zip(worlds.WORLDS, d.mean(axis=1).tolist(), strict=True)))
    fine = tables["precision"]
    return dict(fits=len(tables["metrics"]), audits=768, finer_fits=len(fine),
                primary="gaussian_minus_expected", contrasts=contrasts, methods=averages,
                decisions=audits, same_structure=sum(s["same_structure"] for s in fine),
                max_logit_delta=max(s["max_logit_delta"] for s in fine),
                max_loss_delta=max(abs(s["loss_delta"]) for s in fine))


def compute(jobs):
    tasks = [(w, r, 32_000_000 + i*10_000 + 10*r)
             for i, w in enumerate(worlds.WORLDS) for r in range(64)]
    tables = {}
    panels = {world: [] for world in worlds.WORLDS}
    with ProcessPoolExecutor(jobs) as pool:
        for task, (batch, logits) in zip(tasks, pool.map(run_one, tasks), strict=True):
            if logits.shape != (11, 2048):
                raise ValueError("Missing or repeated models")
            panels[task[0]].append(logits)
            for name, rows in batch.items():
                tables.setdefault(name, []).extend(rows)
    files = {f"{name}.csv": _csv(rows) for name, rows in tables.items()}
    files["summary.json"] = _json(summarize(tables))
    for source, array in panels.items():
        stream = io.BytesIO()
        np.savez_compressed(stream, logits=np.stack(array))
        files[f"{source}.npz"] = stream.getvalue()
    return files


def inputs():
    if check(Path("results/031"))["k"] != .5:
        raise ValueError("Expected the frozen 031 calibration")
    snapshot = sources(("expected_priority", "expected_priority_study"))
    for p in ("results/031/calibration.json", "research/protocols/032.md"):
        snapshot[p] = hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/032"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    folder = args.out
    snapshot = inputs()
    if args.action == "verify":
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if snapshot != manifest["inputs"]:
            raise ValueError("Changed evaluation inputs")
    else:
        folder.mkdir(exist_ok=True, parents=True)
        if any(folder.iterdir()):
            raise FileExistsError("Use an empty output directory")
        manifest = dict(inputs=snapshot, started_utc=datetime.now(timezone.utc).isoformat(),
                        jobs=args.jobs, python=platform.python_version(),
                        packages={p: version(p) for p in ("numpy", "numba", "scipy")})
    files = compute(args.jobs)
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    if inputs() != snapshot:
        raise ValueError("Evaluation inputs changed during execution")
    if args.action == "verify":
        if (hashes != manifest["files"]
                or any((folder / k).read_bytes() != v for k, v in files.items())):
            raise ValueError("Checksum or full retraining mismatch")
    else:
        manifest.update(finished_utc=datetime.now(timezone.utc).isoformat(), files=hashes)
        files["manifest.json"] = _json(manifest)
        for name, data in files.items():
            (folder / name).write_bytes(data)
    results = json.loads(files["summary.json"])
    print(args.action, results["fits"], results["contrasts"][results["primary"]])


if __name__ == "__main__":
    main()
