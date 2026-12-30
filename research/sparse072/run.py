"""Paired 072 runs. Pilot uses only the familiar part of 071."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import time

from research.hybrid071 import run, data
from boostpaths.pathcontrast import PathContrastBoost
import numpy as np
from sklearn.metrics import roc_auc_score

from .controls import fit_control


ROOT = Path("outputs/sparse072")
METHODS = ("sparse", "soft", "trees", *run.BASELINES)
SEEDS = (72041, 72042, 72043)


def ours(name, x, y, tr, val, seed):
    model = PathContrastBoost(policy="tree" if name == "trees" else "split",
                              penalty=0.5 if name == "soft" else 2.04, random_state=seed)
    model.fit(x, y, validation_indices=val)
    curves = model.validation_curves_
    steps = model.estimators_[1].steps_
    details = dict(rounds=model.rounds_.tolist(), weights=model.weights_.tolist(),
                   min_loss=[float(c.min()) for c in curves],
                   best_rounds=[int(c.argmin()) + 1 for c in curves],
                   evaluated=[len(c) for c in curves],
                   counts=Counter(s.challenger.kind if s.challenger else "tree" for s in steps),
                   share=float(np.mean([s.share for s in steps])))
    return model, details


def version(stage):
    from boostpaths import pathcontrast
    from . import controls
    files = [Path(pathcontrast.__file__), Path(controls.__file__), Path(__file__)]
    if stage == "transfer":
        from . import panel
        files.append(Path(panel.__file__))
    else:
        files.append(Path(data.__file__))
    h = sha256(run.fingerprint().encode())
    for f in files:
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def evaluate(stage, task, seed, name, signature):
    path = ROOT / stage / f"{task}-{seed}-{name}.json"
    if path.exists():
        if json.loads(path.read_text())["version"] != signature:
            raise RuntimeError(f"Code changed: stale cache {path}")
        return "cached"
    if stage == "pilot":
        x, y, test, yt = data.load_split(task, seed)
    else:
        from . import panel
        x, y, test, yt = panel.load_split(task, seed)
    train, val = run.inner_split(x, seed)
    if len(np.unique(y[train])) != 2:
        raise ValueError(f"{task}: missing class for inner training")
    fit = fit_control if name in run.BASELINES else ours
    start, wall = time.process_time(), time.perf_counter()
    model, details = fit(name, x, y, train, val, seed)
    cpu, wall = time.process_time() - start, time.perf_counter() - wall
    timestamp = time.perf_counter()
    p = model.predict_proba(test)[:, 1]
    predict = time.perf_counter() - timestamp
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ArithmeticError("Invalid probabilities")
    p = np.clip(p, 1e-15, 1 - 1e-15)
    loss = float(-np.where(yt, np.log(p), np.log1p(-p)).mean())
    row = dict(task=task, seed=seed, model=name, n_train=len(y), n_test=len(yt),
               features=x.shape[1], logloss=loss, auc=float(roc_auc_score(yt, p)),
               brier=float(np.mean((yt - p)**2)), cpu=cpu, wall=wall, predict=predict,
               data_hash=run.digest(x, y, test, yt, train, val), pred_hash=run.digest(p),
               version=signature, **details)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False, sort_keys=True))
    tmp.replace(path)
    return f"{task:20} {seed} {name:10} {loss:.6f} {wall:.2f}s"


def jobs(stage):
    if stage == "pilot":
        return run.jobs("development")
    from . import panel
    return [(task, seed) for seed in SEEDS for task in panel.tasks()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "transfer"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--models", nargs="+", default=METHODS, choices=METHODS)
    args = parser.parse_args()
    (ROOT / args.stage).mkdir(exist_ok=True, parents=True)
    signature = version(args.stage)
    items = [(args.stage, task, seed, name, signature)
             for task, seed in jobs(args.stage) for name in args.models]
    np.random.default_rng(72).shuffle(items)
    print(f"Running {len(items)} jobs, version {signature}", flush=True)
    run.warm()
    with ProcessPoolExecutor(args.workers, initializer=run.warm) as pool:
        futures = [pool.submit(evaluate, *item) for item in items]
        for j, future in enumerate(as_completed(futures)):
            result = future.result()
            if result != "cached":
                print(j + 1, result, flush=True)


if __name__ == "__main__":
    main()
