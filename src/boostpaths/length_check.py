"""Fresh-data follow-up of A after 010. Verification refits all candidates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import cycle3, intervention as iv
from .cli import dump, now, sha
from .noise import table
from .trial_metrics import paired
from .worlds import generate


def panel(cfg, world, rep):
    seeds = np.random.SeedSequence([cfg["seed"], cfg["worlds"].index(world), rep]).spawn(6)
    train, valid, calibrate, test = [generate(world, cfg[key], int(seed.generate_state(1)[0]))
                                   for key, seed in zip(("train", "validation", "calibration", "queries"),
                                                        seeds[:4], strict=True)]
    return (train, valid, calibrate, test, np.random.default_rng(seeds[4]).permutation(len(train.y)),
            int(seeds[5].generate_state(1)[0]))


def task(args):
    cfg, settings, world, rep = args
    train, valid, cal, test, perm, seed = panel(cfg, world, rep)
    tuning, scores = [], []
    with threadpool_limits(limits=1):
        for rate in cfg["noise"]:
            y = train.y.copy()
            y[perm[:round(rate*len(y))]] ^= 1
            for method in cfg["methods"]:
                keys = dict(dataset=world, replicate=rep, noise=rate, method=method)
                candidates = []
                for trial in range(len(settings["profiles"])):
                    model = iv.fit(settings, method, trial, train.X, y, np.zeros(len(y)), seed)
                    val = iv.loss(valid.y, model.margin(valid.X))
                    candidates.append((val, trial, model))
                    tuning.append(dict(**keys, trial=trial, val_loss=val))
                _, trial, chosen = min(candidates, key=lambda x: x[:2])
                raw = chosen.margin(test.X)
                adjustment = LogisticRegression(C=cfg["calibration_C"], tol=1e-10, max_iter=500)
                adjustment.fit(chosen.margin(cal.X)[:, None], cal.y)
                corrected = adjustment.decision_function(raw[:, None])
                scores.append(dict(**keys, trial=trial, expected=iv.loss(test.p, raw),
                                   calibrated=iv.loss(test.p, corrected),
                                   log_loss=iv.loss(test.y, raw), adjusted_loss=iv.loss(test.y, corrected),
                                   ece=iv.calibration(test.y, raw), adjusted_ece=iv.calibration(test.y, corrected),
                                   auc=float(roc_auc_score(test.y, raw)), mean_abs=float(abs(raw).mean()),
                                   intercept=float(adjustment.intercept_[0]),
                                   slope=float(adjustment.coef_[0, 0])))
    return tuning, scores


def summarize(cfg, scores):
    results = {}
    for rate in cfg["noise"]:
        group = [s for s in scores if s["noise"] == rate]
        results[str(rate)] = {name: paired(group, "length", "standard", name, cfg["seed"]+4)
                              for name in ("expected", "calibrated", "log_loss", "auc", "ece")}
    return dict(primary=results[str(cfg["primary_rate"])]["expected"], comparisons=results)


def basis():
    files = [Path(p) for p in ("experiments/012.json", "research/protocols/012.md",
             "src/boostpaths/length_check.py", "src/boostpaths/noise.py",
             "results/010/protocol.lock.json", "results/010/manifest.json")]
    _, base = cycle3.check("010", Path("results/010"))
    return dict(parent_sha256=base["protocol_sha256"], inputs={p.as_posix(): sha(p) for p in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/012"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    out = args.out
    snapshot = basis()
    lock = out / "protocol.lock.json"
    if args.action == "freeze":
        out.mkdir(exist_ok=True, parents=True)
        if any(out.iterdir()):
            raise ValueError("Choose an empty directory")
        dump(lock, dict(frozen_utc=now(), **snapshot))
        print("Frozen", sha(lock))
        return
    if any(cycle3.read(lock)[k] != v for k, v in snapshot.items()):
        raise ValueError("Changed inputs")
    if args.action == "run" and any(p != lock for p in out.iterdir()):
        raise ValueError("Choose a fresh run directory")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    cfg = cycle3.read(Path("experiments/012.json"))
    settings = cycle3.read(Path("experiments/010.json"))
    tasks = product([cfg], [settings], cfg["worlds"], range(cfg["replicates"]))
    tuning, scores = [], []
    started = now()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for t, s in pool.map(task, tasks):
            tuning.extend(t)
            scores.extend(s)
    if basis() != snapshot:
        raise ValueError("Inputs changed during fitting")
    for name, rows in (("tuning", tuning), ("metrics", scores)):
        path = out / f"{name}.csv"
        if args.action == "run":
            path.write_bytes(table(rows))
        elif table(rows) != path.read_bytes():
            raise ValueError(f"{name} differs on refit")
    manifest = dict(id="012", **cycle3.evidence(out), outcome=summarize(cfg, scores))
    if args.action == "run":
        dump(out/"manifest.json", dict(started_utc=started, finished_utc=now(), **manifest))
    elif any(cycle3.read(out/"manifest.json")[k] != v for k, v in manifest.items()):
        raise ValueError("Incorrect manifest")
    print(args.action, manifest["outcome"]["primary"])


if __name__ == "__main__":
    main()
