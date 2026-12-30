"""Paired CPU benchmark. Invoke as python -m research.hybrid071.run."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from sklearn.metrics import roc_auc_score

from boostpaths.contrast import ContrastBoost
from . import data
from .baselines import fit_baseline, MAX_ROUNDS, PATIENCE


CACHE = Path("outputs/hybrid071/runs")
SEEDS = (71031, 71032, 71033)
BASELINES = ("catboost", "lightgbm", "xgboost")
METHODS = ("split", "tree", "train", *BASELINES)


def inner_split(x, seed):
    # Duplicate profiles must not straddle the training and selection sets.
    _, ids = np.unique(data._profile_keys(x), return_inverse=True)
    order = np.random.default_rng(seed + 500).permutation(ids.max() + 1)
    val = order[ids] < (len(order) + 4) // 5
    return np.flatnonzero(~val), np.flatnonzero(val)


def fit_ours(name, x, y, train, val, seed):
    trials = []
    for k, (depth, l2) in enumerate(((6, 3.0), (4, 6.0))):
        params = dict(policy=name, depth=depth, l2=l2, random_state=seed)
        m = ContrastBoost(**params, n_estimators=MAX_ROUNDS).fit(
            x[train], y[train], eval_set=(x[val], y[val]), patience=PATIENCE)
        trials.append(dict(config=k, params=params, rounds=m.n_estimators_,
                           evaluated=len(m.validation_loss_), val_loss=float(m.validation_loss_.min())))
    choice = min(trials, key=lambda row: row["val_loss"])
    m = ContrastBoost(**choice["params"], n_estimators=choice["rounds"]).fit(x, y)
    counts = Counter(s.challenger.kind if s.challenger else "tree" for s in m.steps_)
    return m, dict(config=choice["config"], rounds=choice["rounds"], val_loss=choice["val_loss"],
                   trials=trials, counts=counts, share=float(np.mean([s.share for s in m.steps_])))


def digest(*arrays):
    checksum = sha256()
    for a in arrays:
        checksum.update(str((a.shape, a.dtype.str)).encode())
        checksum.update(np.ascontiguousarray(a).view("u1"))
    return checksum.hexdigest()


def evaluate(name, task, seed, folder, version):
    path = folder / f"{task}-{seed}-{name}.json"
    if path.exists():
        if json.loads(path.read_text())["version"] != version:
            raise RuntimeError(f"Code changed, use a separate output directory from {folder}")
        return "cached"
    x, y, test, yt = data.load_split(task, seed)
    train, val = inner_split(x, seed)
    if len(np.unique(y[train])) != 2 or len(np.unique(y[val])) != 2:
        raise ValueError(f"{task}: missing class in the inner split")
    fit = fit_baseline if name in BASELINES else fit_ours
    start, wall = time.process_time(), time.perf_counter()
    model, details = fit(name, x, y, train, val, seed)
    train_cpu, train_wall = time.process_time() - start, time.perf_counter() - wall
    start = time.perf_counter()
    p = model.predict_proba(test)[:, 1]
    predict_wall = time.perf_counter() - start
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ArithmeticError("Invalid probabilities")
    p = np.clip(p, 1e-15, 1 - 1e-15)
    loss = float(-np.where(yt, np.log(p), np.log1p(-p)).mean())
    row = dict(task=task, seed=seed, model=name, n_train=len(y), n_test=len(yt),
               features=x.shape[1], logloss=loss, auc=float(roc_auc_score(yt, p)),
               brier=float(np.mean((yt - p)**2)), cpu=train_cpu, wall=train_wall,
               predict=predict_wall, data_hash=digest(x, y, test, yt, train, val),
               pred_hash=digest(p), version=version, **details)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False, sort_keys=True))
    tmp.replace(path)
    return f"{task:15} {seed} {name:10} {loss:.6f} {details['rounds']:3} {train_wall:.2f}s"


def warm():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 5))
    y = (x[:, 0] > 0).astype(np.int8)
    ContrastBoost(n_estimators=2).fit(x, y).predict_proba(x[:5])


def jobs(stage):
    familiar = [name for name in data.tasks() if name not in data.external_tasks()]
    tasks = familiar if stage == "development" else data.external_tasks()
    return [(task, seed) for seed in SEEDS for task in tasks
            if stage == "development" or seed == SEEDS[0] or task not in data.fixed_tasks()]


def fingerprint():
    import boostpaths.contrast as c
    import boostpaths.contrast_kernel as k
    from . import baselines
    files = [Path(m.__file__) for m in (c, k, baselines)] + [Path(__file__)]
    return sha256(b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files)).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["development", "external"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--folder", type=Path, default=CACHE)
    parser.add_argument("--models", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--tasks", nargs="+")
    args = parser.parse_args()
    version = fingerprint()
    args.folder.mkdir(parents=True, exist_ok=True)
    items = [(m, task, seed, args.folder, version) for task, seed in jobs(args.stage)
             if not args.tasks or task in args.tasks for m in args.models]
    if not items:
        parser.error("No matching tasks")
    np.random.default_rng(71).shuffle(items)
    warm()
    print(f"Running {len(items)} jobs, version {version}", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=warm) as executor:
        futures = [executor.submit(evaluate, *item) for item in items]
        for j, future in enumerate(as_completed(futures)):
            result = future.result()
            if result != "cached":
                print(j + 1, result, flush=True)


if __name__ == "__main__":
    main()
