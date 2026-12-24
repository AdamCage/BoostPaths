"""Public-data external check of length penalization. See research/protocols/014.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from importlib import metadata
from itertools import combinations, product
import json
import os
from pathlib import Path
import platform

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import cohorts, cycle3, intervention as iv
from .cli import dump, now, sha
from .noise import table
from .trial_metrics import paired

CONFIG = Path("experiments/014.json")
PARTS = ("train", "validation", "calibration", "test")


def plan():
    settings, parent = cycle3.plan("010")
    cfg = cycle3.read(CONFIG)
    extra = [CONFIG, Path("research/protocols/014.md"), Path("src/boostpaths/noise.py"),
             Path("src/boostpaths/cycle3.py"), Path("src/boostpaths/public_calibration.py")]
    inputs = {**parent["inputs"], **{p.as_posix(): sha(p) for p in extra}}
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return cfg, settings, dict(inputs=inputs, protocol_sha256=digest)


def split(cfg, dataset, rep, total):
    seed = np.random.SeedSequence([cfg["seed"], cfg["datasets"].index(dataset), rep])
    rng, flip = map(np.random.default_rng, seed.spawn(2))
    bounds = np.cumsum([cfg[k] for k in PARTS])
    if bounds[-1] > total:
        raise ValueError("Too few unique rows for disjoint samples")
    order = rng.permutation(total)[:bounds[-1]]
    if np.unique(order).size != bounds[-1]:
        raise ValueError("Shared row across roles")
    parts = dict(zip(PARTS, np.split(order, bounds[:-1]), strict=True))
    parts["flipped_positions"] = flip.permutation(cfg["train"])[:cfg["flips"]["symmetric"]]
    return parts


@lru_cache(maxsize=4)
def cohort(name):
    X, y = cohorts.load(name)
    if len(np.unique(X, axis=0)) != len(y):
        raise ValueError("Source contains duplicate features")
    return X, y


def platt(cfg, logits, y):
    if len(y) == 0:
        return 1., 0., "uncalibrated"
    if np.unique(y).size == 1:
        return 1., 0., "one_class"
    fit = LogisticRegression(**cfg["platt"]).fit(logits[:, None], y)
    if fit.n_iter_[0] >= cfg["platt"]["max_iter"]:
        raise ValueError("Calibration did not converge")
    return float(fit.coef_[0, 0]), float(fit.intercept_[0]), "platt"


def task(args):
    cfg, settings, dataset, rep = args
    X, y = cohort(dataset)
    indices = split(cfg, dataset, rep, len(y))
    train, val, cal, test = (indices[p] for p in PARTS)
    tuning, scores, validations, selected = [], [], [], []
    with threadpool_limits(limits=1):
        for noise, flips in cfg["flips"].items():
            labels = y[train].copy()
            labels[indices["flipped_positions"][:flips]] ^= 1
            if int(np.sum(y[train] != labels)) != flips:
                raise ValueError("Incorrect number of training label flips")
            for method in cfg["methods"]:
                key = dict(dataset=dataset, replicate=rep, noise=noise, method=method)
                candidates = []
                for trial in range(len(settings["profiles"])):
                    model = iv.fit(settings, method, trial, X[train], labels,
                                   np.zeros(len(labels)), cfg["seed"]+rep)
                    logits = model.margin(X[val])
                    validations.append(logits)
                    value = iv.loss(y[val], logits)
                    tuning.append(dict(**key, trial=trial, val_loss=value))
                    candidates.append((value, trial, model))
                _, trial, chosen = min(candidates, key=lambda a: a[:2])
                logits_cal, raw = chosen.margin(X[cal]), chosen.margin(X[test])
                selected.append(np.r_[logits_cal, raw])
                for budget in cfg["budgets"]:
                    targets = y[cal[:budget]]
                    slope, offset, status = platt(cfg, logits_cal[:budget], targets)
                    z = slope*raw+offset
                    auc = (float(roc_auc_score(y[test], z)) if np.unique(y[test]).size == 2
                           else None)
                    scores.append(dict(**key, trial=trial, budget=budget, calibration=status,
                                       positives=int(targets.sum()), slope=slope, intercept=offset,
                                       log_loss=iv.loss(y[test], z), ece=iv.calibration(y[test], z),
                                       brier=float(np.mean((expit(z)-y[test])**2)), auc=auc))
    arrays = dict(**indices, validation_logits=np.stack(validations),
                  selected_logits=np.stack(selected))
    return dataset, rep, len(y), tuning, scores, arrays


def overlap(total, tests):
    panels = [set(map(int, a)) for a in tests]
    counts = [len(a & b) for a, b in combinations(panels, 2)]
    covered = len(set().union(*panels))
    return dict(rows=total, ever_test=covered, coverage=covered/total, pairs=len(counts),
                mean=float(np.mean(counts)), minimum=min(counts), maximum=max(counts))


def contrast(cfg, scores):
    index = {}
    for row in scores:
        key = tuple(row[k] for k in ("noise", "budget", "dataset", "replicate", "method"))
        if key in index:
            raise ValueError("Duplicate score")
        index[key] = row
    if len(index) != (len(cfg["flips"])*len(cfg["budgets"])*len(cfg["datasets"])
                      *cfg["replicates"]*len(cfg["methods"])):
        raise ValueError("Incomplete panel design")
    contrasts, details = [], {}
    for noise, budget in product(cfg["flips"], cfg["budgets"]):
        group = []
        for name, rep in product(cfg["datasets"], range(cfg["replicates"])):
            base, length = [index[noise, budget, name, rep, m] for m in ("standard", "length")]
            if base["calibration"] != length["calibration"] or base["positives"] != length["positives"]:
                raise ValueError("Unpaired calibration samples")
            group += [base, length]
            contrasts.append(dict(dataset=name, replicate=rep, noise=noise, budget=budget,
                                  standard=base["log_loss"], length=length["log_loss"],
                                  difference=length["log_loss"]-base["log_loss"],
                                  fallback=int(base["calibration"] == "one_class")))
        result = paired(group, "length", "standard", "log_loss", cfg["seed"]+7)
        by_data = result["by_dataset"]
        result["without_table"] = {
            k: float(np.mean([x for s, x in by_data.items() if s != k])) for k in by_data}
        result["means"] = {m: float(np.mean([r["log_loss"] for r in group if r["method"] == m]))
                           for m in cfg["methods"]}
        result["fallback_pairs"] = sum(r["calibration"] == "one_class" for r in group[::2])
        result["negative_slopes"] = sum(r["slope"] < 0 for r in group)
        details.setdefault(noise, {})[str(budget)] = result
    key = cfg["primary"]
    return contrasts, dict(primary=details[key["noise"]][str(key["budget"])], comparisons=details)


def run(cfg, settings, out, jobs, verify):
    for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env] = "1"
    tasks = product([cfg], [settings], cfg["datasets"], range(cfg["replicates"]))
    tuning, scores = [], []
    panels, sizes, tests = {}, {}, {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for dataset, rep, n, trials, results, arrays in pool.map(task, tasks):
            tuning.extend(trials)
            scores.extend(results)
            sizes[dataset] = n
            tests.setdefault(dataset, []).append(arrays["test"])
            for field, a in arrays.items():
                panels.setdefault(field, []).append(a)
    differences, outcome = contrast(cfg, scores)
    outcome["test_overlap"] = {d: overlap(sizes[d], tests[d]) for d in cfg["datasets"]}
    archive = out/"panels.npz"
    if verify:
        with np.load(archive, allow_pickle=False) as saved:
            if set(saved.files) != set(panels):
                raise ValueError("Unexpected panel fields")
            for name, arrays in panels.items():
                np.testing.assert_array_equal(saved[name], np.stack(arrays))
    else:
        np.savez_compressed(archive, **{k: np.stack(v) for k, v in panels.items()})
    for name, records in (("tuning", tuning), ("metrics", scores), ("paired", differences)):
        file = out/f"{name}.csv"
        if verify:
            if file.read_bytes() != table(records):
                raise ValueError(f"{name} differs after refit")
        else:
            file.write_bytes(table(records))
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/014"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    cfg, settings, basis = plan()
    out = args.out
    lock, manifest = out/"protocol.lock.json", out/"manifest.json"
    if args.action == "freeze":
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("Choose an empty directory")
        dump(lock, dict(frozen_utc=now(), **basis))
        print("Frozen", out, basis["protocol_sha256"])
        return
    frozen = cycle3.read(lock)
    if any(frozen[key] != value for key, value in basis.items()):
        raise ValueError("Protocol inputs changed")
    verify = args.action == "verify"
    if not verify and any(p != lock for p in out.iterdir()):
        raise ValueError("Choose a fresh frozen directory")
    if verify:
        doc = cycle3.read(manifest)
        if any(doc[k] != v for k, v in cycle3.evidence(out).items()):
            raise ValueError("Evidence differs from saved hashes")
    started = now()
    outcome = run(cfg, settings, out, args.jobs, verify)
    if plan()[2] != basis or cycle3.read(lock) != frozen:
        raise ValueError("Inputs changed during computation")
    fields = dict(id=cfg["id"], protocol_sha256=basis["protocol_sha256"],
                  outcome=outcome, **cycle3.evidence(out))
    if verify:
        if any(doc[k] != v for k, v in fields.items()):
            raise ValueError("Recomputed results differ")
    else:
        packages = ("numpy", "scipy", "scikit-learn", "numba", "llvmlite")
        dump(manifest, dict(started_utc=started, finished_utc=now(), python=platform.python_version(),
                            versions={p: metadata.version(p) for p in packages}, jobs=args.jobs, **fields))
    print(args.action, out, outcome["primary"])


if __name__ == "__main__":
    main()
