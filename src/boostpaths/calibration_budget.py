"""Experiment 013. Paired noise mechanisms, nested budgets and calibration controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import platform

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import cycle3, intervention as iv
from .cli import dump, now, sha
from .noise import table
from .worlds import generate


def panel(cfg, world, rep):
    root = np.random.SeedSequence([cfg["seed"], cfg["worlds"].index(world), rep])
    seeds = [int(s.generate_state(1)[0]) for s in root.spawn(6)]
    sizes = [cfg["train"], cfg["validation"], max(cfg["budgets"]), cfg["queries"]]
    return (*(generate(world, n, seed) for n, seed in zip(sizes, seeds[:4], strict=True)),
            seeds[4], seeds[5])


def plans(cfg, y, zone, seed):
    """Fixed total count. Local changes preserve both class-conditional counts."""
    n, m = len(y), cfg["flips"]
    if m > n or m <= 0 or cfg["local_weight"] <= 0:
        raise ValueError("Invalid noise settings")
    keys = np.random.default_rng(seed).exponential(size=n)
    symmetric = np.argsort(keys, kind="stable")[:m]
    positives = int(sum(map(int, y)))
    target = round(positives * (m/n + cfg["class_gap"]*(1-positives/n)))
    asym_count = min(m, positives, max(0, m-(n-positives), target))

    def within_class(one, weights):
        selected = []
        order = np.argsort(keys/weights, kind="stable")
        for value, k in [(1, one), (0, m-one)]:
            selected.extend(order[y[order] == value][:k])
        if len(selected) != m:
            raise ValueError("Class count infeasible")
        return np.sort(selected)

    return dict(clean=np.empty(0, int), symmetric=np.sort(symmetric),
                asymmetric=within_class(asym_count, 1.),
                localized=within_class(int(y[symmetric].sum()), np.where(zone, cfg["local_weight"], 1.)))


def adjustment(kind, margins, labels, C):
    """Return intercept, slope and a one-class fallback indicator."""
    if kind == "raw":
        if len(labels):
            raise ValueError("Raw has no calibration labels")
        return 0., 1., 0
    if not len(labels) or len(margins) != len(labels) or kind not in ("offset", "platt"):
        raise ValueError("Invalid calibration design")
    if np.ptp(labels) == 0:
        return 0., 1., 1
    if kind == "offset":
        shift = brentq(lambda z: float(expit(margins+z).mean()-labels.mean()),
                       -float(margins.max())-45., -float(margins.min())+45.)
        return shift, 1., 0
    lr = LogisticRegression(C=C, tol=1e-10, max_iter=500)
    lr.fit(margins[:, None], labels)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0]), 0


def conditions(cfg):
    return [(kind, n) for n in cfg["budgets"]
            for kind in (("raw",) if n == 0 else ("offset", "platt"))]


def fit_candidates(settings, method, X, y, seed):
    return [iv.fit(settings, method, trial, X, y, np.zeros(len(y)), seed)
            for trial in range(len(settings["profiles"]))]


def task(args):
    cfg, settings, world, rep = args
    train, valid, cal, test, noise_seed, model_seed = panel(cfg, world, rep)
    border = float(np.quantile(train.X[:, 0], cfg["quantile"]))
    zone = train.X[:, 0] > border
    region = test.X[:, 0] > border
    allocations = plans(cfg, train.y, zone, noise_seed)
    splits, tuning, fixed, metrics = [], [], [], []
    with threadpool_limits(limits=1):
        for mechanism in cfg["mechanisms"]:
            keys = dict(dataset=world, replicate=rep, mechanism=mechanism)
            flip = allocations[mechanism]
            labels = train.y.copy()
            labels[flip] ^= 1
            splits.append(dict(**keys, total=len(flip), one_to_zero=int(train.y[flip].sum()),
                               zero_to_one=int(len(flip)-train.y[flip].sum()),
                               area_count=int(zone[flip].sum()), boundary=border, test_area=int(region.sum()),
                               positive_before=int(train.y.sum()), positive_after=int(labels.sum()),
                               indices=" ".join(map(str, flip))))
            for method in cfg["methods"]:
                group = dict(**keys, method=method)
                candidates = fit_candidates(settings, method, train.X, labels, model_seed)
                # The fixed candidate sees no validation or calibration labels.
                j = cfg["fixed_profile"]
                raw_fixed = candidates[j].margin(test.X)
                fixed.append(dict(**group, trial=j, expected=iv.loss(test.p, raw_fixed),
                                  log_loss=iv.loss(test.y, raw_fixed),
                                  auc=float(roc_auc_score(test.y, raw_fixed))))
                errors = [iv.loss(valid.y, model.margin(valid.X)) for model in candidates]
                tuning.extend(dict(**group, trial=i, val_loss=err) for i, err in enumerate(errors))
                index = int(np.argmin(errors))
                model = candidates[index]
                source = model.margin(cal.X)
                raw = model.margin(test.X)
                raw_auc = float(roc_auc_score(test.y, raw))
                for kind, k in conditions(cfg):
                    a, b, fallback = adjustment(kind, source[:k], cal.y[:k], cfg["calibration_C"])
                    prediction = a+b*raw
                    auc = raw_auc if b > 0 else (1.-raw_auc if b < 0 else .5)
                    metrics.append(dict(**group, budget=k, calibrator=kind, trial=index,
                                        expected=iv.loss(test.p, prediction),
                                        log_loss=iv.loss(test.y, prediction),
                                        ece=iv.calibration(test.y, prediction), auc=auc,
                                        inside=iv.loss(test.p[region], prediction[region]),
                                        outside=iv.loss(test.p[~region], prediction[~region]),
                                        positives=int(cal.y[:k].sum()), fallback=fallback,
                                        intercept=a, slope=b))
    return splits, tuning, fixed, metrics


def paired_stats(cfg, difference, draws):
    """Resample whole paired trials. All mechanisms use the same bootstrap draws."""
    if difference.shape != (len(cfg["worlds"]), cfg["replicates"]) or not np.isfinite(difference).all():
        raise ValueError("Invalid contrasts")
    bootstrap = np.array([d[idx].mean(axis=1) for d, idx in zip(difference, draws, strict=True)]).mean(0)
    lo, hi = np.quantile(bootstrap, [.025, .975])
    return dict(mean=float(difference.mean()), low=float(lo), high=float(hi),
                wins=int((difference < 0).sum()), pairs=int(difference.size),
                by_world={k: float(v.mean()) for k, v in zip(cfg["worlds"], difference, strict=True)})


def summarize(cfg, metrics, fixed):
    draws = np.random.default_rng(cfg["seed"]+4).integers(
        cfg["replicates"], size=(len(cfg["worlds"]), cfg["resamples"], cfg["replicates"]))
    index = {}
    for row in metrics:
        key = (row["mechanism"], row["calibrator"], row["budget"], row["method"],
               row["dataset"], row["replicate"])
        if key in index:
            raise ValueError("Duplicate comparison")
        index[key] = row
    if len(index) != (len(cfg["mechanisms"])*len(conditions(cfg))*len(cfg["methods"])
                      *len(cfg["worlds"])*cfg["replicates"]):
        raise ValueError("Incomplete design")

    def values(mechanism, kind, budget, method, field):
        return np.array([[index[mechanism, kind, budget, method, d, i][field]
                          for i in range(cfg["replicates"])] for d in cfg["worlds"]])

    result, deltas = {}, {}
    for mechanism in cfg["mechanisms"]:
        by_budget = result[mechanism] = {}
        original = values(mechanism, "raw", 0, "length", "expected")
        for kind, k in conditions(cfg):
            group = by_budget[f"{kind}_{k}"] = {}
            for column in ("expected", "log_loss", "ece", "auc", "inside", "outside"):
                a, b = [values(mechanism, kind, k, method, column) for method in ("length", "standard")]
                group[column] = dict(length=float(a.mean()), standard=float(b.mean()),
                                     **paired_stats(cfg, a-b, draws))
                if column == "expected":
                    deltas[mechanism, kind, k] = a-b
                    group["raw_length_minus_calibrated_standard"] = paired_stats(cfg, original-b, draws)
            group["fallback_pairs"] = int(values(mechanism, kind, k, "length", "fallback").sum())
        subset = {(r["dataset"], r["replicate"], r["method"]):r["expected"]
                  for r in fixed if r["mechanism"] == mechanism}
        if len(subset) != len(cfg["worlds"])*cfg["replicates"]*2:
            raise ValueError("Incomplete fixed control")
        fixed_diff = np.array([[subset[d, i, "length"]-subset[d, i, "standard"]
                                for i in range(cfg["replicates"])] for d in cfg["worlds"]])
        by_budget["fixed"] = paired_stats(cfg, fixed_diff, draws)
    contrasts = {f"{kind}_{k}": paired_stats(cfg, deltas["localized", kind, k]
                                             - deltas["symmetric", kind, k], draws)
                 for kind, k in conditions(cfg)}
    m, name, n = cfg["primary"]
    return dict(primary=result[m][f"{name}_{n}"]["expected"], comparisons=result,
                localized_minus_symmetric=contrasts)


def snapshot():
    cfg = cycle3.read(Path("experiments/013.json"))
    settings, parent = cycle3.check("010", Path("results/010"))
    paths = ["experiments/013.json", cfg["protocol"], "src/boostpaths/calibration_budget.py",
             "src/boostpaths/noise.py", "results/010/protocol.lock.json"]
    inputs = {**parent["inputs"], **{p: sha(Path(p)) for p in paths}}
    code = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return cfg, settings, dict(inputs=inputs, protocol_sha256=code)


def run(action, out, jobs):
    cfg, settings, basis = snapshot()
    lock = out/"protocol.lock.json"
    if action == "freeze":
        out.mkdir(exist_ok=True, parents=True)
        if any(out.iterdir()):
            raise ValueError("Use an empty directory")
        dump(lock, dict(frozen_utc=now(), **basis))
        print("Frozen", basis["protocol_sha256"])
        return
    if any(cycle3.read(lock)[k] != v for k, v in basis.items()):
        raise ValueError("Frozen plan differs")
    if action == "run" and any(p != lock for p in out.iterdir()):
        raise ValueError("Use a fresh frozen directory")
    todo = product([cfg], [settings], cfg["worlds"], range(cfg["replicates"]))
    started = now()
    data = {"noise": [], "tuning": [], "fixed": [], "metrics": []}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, records in enumerate(pool.map(task, todo), 1):
            for target, chunk in zip(data.values(), records, strict=True):
                target.extend(chunk)
            if i % cfg["replicates"] == 0:
                print(action, i, "panels", flush=True)
    stats = summarize(cfg, data["metrics"], data["fixed"])
    if snapshot()[2] != basis:
        raise ValueError("Changed inputs")
    for name, rows in data.items():
        path = out/f"{name}.csv"
        if action == "run":
            path.write_bytes(table(rows))
        elif path.read_bytes() != table(rows):
            raise ValueError(f"{name} differs from refits")
    evidence = dict(id=cfg["id"], protocol_sha256=basis["protocol_sha256"], **cycle3.evidence(out),
                    sizes={name: len(rows) for name, rows in data.items()}, outcome=stats)
    if action == "run":
        dump(out/"manifest.json", dict(started_utc=started, finished_utc=now(), jobs=jobs,
                                      python=platform.python_version(), **evidence))
    else:
        recorded = cycle3.read(out/"manifest.json")
        if any(recorded[k] != v for k, v in evidence.items()):
            raise ValueError("Recomputation differs")
    print(action, stats["primary"])


if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/013"))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    run(args.action, args.out, args.jobs)
