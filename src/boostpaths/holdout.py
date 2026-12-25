"""Nested task-level comparison on the frozen 028 panel, CPU only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform
from time import perf_counter

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import engines, priority
from .holdout_data import TASKS, load_task
from .noise import loss
from .selection import csv_bytes, digest

METHODS = ("history", "zero", "standard", "shuffle", "lightgbm")
ORDER = ("lightgbm", "zero", "standard", "shuffle")
CLINICAL = {"wdbc", "haberman", "mammography", "liver", "thoracic", "retinopathy",
            "failure", "diabetes", "thyroid"}
PREFIX = np.arange(8, 129, 8)
BASE = tuple(product((.05, .12), ((7, 16), (15, 8)), (1., 5.)))
DELTA = .001
N_PROFILES = 24


def fit(method, profile, X, y, seed, rounds):
    base, option = divmod(profile, 3)
    eta, (leaves, minimum), l2 = BASE[base]
    if method == "lightgbm":
        l1, gain, bag, feat, smooth = ((0., 0., 1., 1., 0.), (.5, 0., .8, .8, 0.),
                                      (0., .2, 1., 1., 5.))[option]
        params = dict(objective="binary", boost_from_average=True, learning_rate=eta,
                      num_leaves=leaves, max_bin=63, lambda_l2=l2, lambda_l1=l1,
                      min_data_in_leaf=minimum, min_gain_to_split=gain, path_smooth=smooth,
                      bagging_fraction=bag, bagging_freq=int(bag < 1), feature_fraction=feat,
                      seed=seed, bagging_seed=seed, feature_fraction_seed=seed,
                      deterministic=True, force_col_wise=True, num_threads=1, verbosity=-1)
        return lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=rounds,
                         keep_training_booster=True).free_dataset()
    standard = method == "standard"
    return priority.fit(X, y, mode=method, seed=seed, eta=eta, l2=l2, rounds=rounds,
                        leaves=leaves, min_rows=minimum, n_bins=16,
                        lam=0. if standard else (0., .5, 1.)[option],
                        min_gain=(0., .02, .10)[option] if standard else 0.)


def prefixes(method, model, X):
    if method == "lightgbm":
        # The base margin of this binary GBDT is included in the first tree.
        ids = engines._leaf(method, model, X)
        values = [np.fromstring(line[11:], sep=" ") for line in model.model_to_string().splitlines()
                  if line.startswith("leaf_value=")]
        v = np.column_stack([a[b] for a, b in zip(values, ids.T, strict=True)])
    else:
        v = model.trace(X)[1]
    margins = v.cumsum(axis=1)
    if method == "lightgbm":
        np.testing.assert_allclose(margins[:, -1], engines.margin(method, model, X),
                                   atol=1e-10, rtol=0)
    return margins[:, np.minimum(PREFIX, margins.shape[1])-1]


def folds(y, k, seed):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def tune(X, y, seed):
    """Only outer-training data enter this function. Pool inner losses by row."""
    panel = np.zeros((len(METHODS), N_PROFILES, len(PREFIX)))
    for j, (train, val) in enumerate(folds(y, 3, seed)):
        A, target, V = X[train], y[train], X[val]
        common = {}
        for m, method in enumerate(METHODS):
            for p in range(N_PROFILES):
                if method != "lightgbm" and p in common:
                    values = common[p]
                else:
                    model = fit(method, p, A, target, seed+j+1, 128)
                    values = loss(prefixes(method, model, V), y[val, None]).sum(axis=0)
                    if method == "history" and p % 3 == 0:
                        common[p] = values
                panel[m, p] += values
    return panel / len(y)


def select(scores):
    if (scores.shape != (len(METHODS), N_PROFILES, len(PREFIX))
            or not np.isfinite(scores).all() or np.any(scores < 0)):
        raise ValueError("Invalid validation loss array")
    for item in scores[1:-1]:
        np.testing.assert_array_equal(item[::3], scores[0, ::3])
    return [divmod(int(row.argmin()), len(PREFIX)) for row in scores]


def refit(X, y, X_test, seed, chosen):
    predictions = []
    for method, (profile, prefix) in zip(METHODS, chosen, strict=True):
        model = fit(method, profile, X, y, seed+4, int(PREFIX[prefix]))
        z = (engines.margin(method, model, X_test) if method == "lightgbm"
             else model.margin(X_test))
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite held-out predictions")
        predictions.append(z)
    return np.array(predictions)


def split_info(name, y, f):
    s = 28_000_000 + TASKS.index(name)*1000
    (train, test) = folds(y, 5, s)[f]
    return train, test, s+100*(f+1)


def run_fold(task):
    name, f = task
    X, y = load_task(name)
    train, test, seed = split_info(name, y, f)
    scores = tune(X[train], y[train], seed)
    chosen = select(scores)
    logits = refit(X[train], y[train], X[test], seed, chosen)
    return scores, logits


def summarize(rows, choices):
    if [r["task"] for r in rows] != list(TASKS):
        raise ValueError("Unexpected task order")
    idx = np.random.default_rng(28001).integers(len(rows), size=(20000, len(rows)))
    results = {}
    passed = True
    for other in ORDER:
        d = np.array([r["history"]-r[other] for r in rows])
        low, high = np.quantile(d[idx].mean(axis=1), [.025, .975])
        loo = {name: (d.sum()-v)/(len(d)-1) for name, v in zip(TASKS, d, strict=True)}
        results[other] = dict(mean=d.mean(), low=low, high=high,
                              wins=int((d < 0).sum()), ties=int((d == 0).sum()),
                              losses=int((d > 0).sum()), confirmatory=passed,
                              leave_one_out=loo, without_clinical=np.mean(
                                  [x for x, name in zip(d, TASKS) if name not in CLINICAL]),
                              observed=np.mean([x for x, name in zip(d, TASKS)
                                                if name not in ("magic", "tictactoe")]))
        passed = passed and bool(high < -DELTA)
    return dict(contrasts=results, delta=DELTA, all_passed=passed,
                tasks=len(rows), observations=sum(r["n"] for r in rows),
                mean={m: np.mean([r[m] for r in rows]) for m in METHODS},
                zero_selected={m: sum(r["profile"] % 3 == 0 for r in choices if r["method"] == m)
                               for m in ("history", "zero", "shuffle")})


def analyze(archive, *, check_refits=False):
    """Rebuild choices and task contrasts. Optionally retrain the 550 outer models."""
    choices, rows = [], []
    expected = {f"{name}_{f}_{part}" for name in TASKS for f in range(5)
                for part in ("inner", "logits")}
    if set(archive) != expected:
        raise ValueError("Incomplete or unexpected panel")
    for name in TASKS:
        X, y = load_task(name)
        pred = np.full((len(METHODS), len(y)), np.nan)
        for f in range(5):
            train, test, seed = split_info(name, y, f)
            scores = archive[f"{name}_{f}_inner"]
            chosen = select(scores)
            logits = archive[f"{name}_{f}_logits"]
            if (logits.shape != (len(METHODS), len(test)) or not np.isfinite(logits).all()
                    or np.isfinite(pred[:, test]).any()):
                raise ValueError("Invalid outer predictions")
            pred[:, test] = logits
            if check_refits:
                rebuilt = refit(X[train], y[train], X[test], seed, chosen)
                np.testing.assert_allclose(logits, rebuilt, rtol=0., atol=1e-10)
            for m, (p, t) in enumerate(chosen):
                choices.append(dict(task=name, fold=f, method=METHODS[m], profile=p,
                                    rounds=int(PREFIX[t]), inner=scores[m, p, t],
                                    test=loss(logits[m], y[test]).mean(), n=len(test)))
        if not np.isfinite(pred).all():
            raise ValueError("Uncovered observations")
        rows.append(dict(task=name, n=len(y), **dict(zip(METHODS, loss(pred, y).mean(axis=1)))))
    return {"tasks.csv": csv_bytes(rows), "choices.csv": csv_bytes(choices),
            "summary.json": encode(summarize(rows, choices))}


def encode(obj):
    return (json.dumps(obj, indent=2, allow_nan=False)+"\n").encode()


def inputs():
    files = ["research/protocols/028.md", "research/holdout-sources.md",
             "research/protocols/026.md", "env/regularization/uv.lock",
             *(f"src/boostpaths/{m}.py" for m in ("holdout_data", "holdout", "priority",
                                                  "trajectory", "selection", "noise", "engines"))]
    return {f: digest(f) for f in files}


def run(folder, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise FileExistsError("Output directory must be empty")
    snapshot = inputs()
    for name in TASKS:
        load_task(name)
    tasks = list(product(TASKS, range(5)))
    panel = {}
    start = perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        for i, ((name, f), (scores, logits)) in enumerate(
                zip(tasks, pool.map(run_fold, tasks), strict=True), 1):
            panel[f"{name}_{f}_inner"] = scores
            panel[f"{name}_{f}_logits"] = logits
            if i % 5 == 0:
                print(i, "of", len(tasks), "outer folds", round(perf_counter()-start, 1),
                      "seconds", flush=True)
    duration = perf_counter()-start
    if inputs() != snapshot:
        raise ValueError("Input changed during execution")
    np.savez_compressed(folder/"panel.npz", **panel)
    derived = analyze(panel)
    for name, data in derived.items():
        (folder/name).write_bytes(data)
    manifest = dict(inputs=snapshot, methods=METHODS, python=platform.python_version(),
                    packages={lib: version(lib) for lib in
                              ("numba", "numpy", "lightgbm", "scikit-learn", "scipy")},
                    jobs=jobs, wall_seconds=duration, inner_fits=len(tasks)*3*(24*5-8*3),
                    outer_fits=len(tasks)*len(METHODS),
                    files={k: sha256((folder/k).read_bytes()).hexdigest()
                           for k in ["panel.npz", *derived]})
    (folder/"manifest.json").write_bytes(encode(manifest))


def verify(folder, check_refits=False):
    info = json.loads((folder/"manifest.json").read_bytes())
    if (info["inputs"] != inputs() or info["methods"] != list(METHODS)
            or set(info["files"]) != {"panel.npz", "tasks.csv", "choices.csv", "summary.json"}
            or any(sha256((folder/k).read_bytes()).hexdigest() != v
                   for k, v in info["files"].items())):
        raise ValueError("Input or output checksum mismatch")
    with np.load(folder/"panel.npz", allow_pickle=False) as archive:
        derived = analyze(archive, check_refits=check_refits)
    if any((folder/k).read_bytes() != v for k, v in derived.items()):
        raise ValueError("Replay mismatch")
    result = json.loads(derived["summary.json"])
    print(result["tasks"], "tasks", result["observations"], "OOF observations")
    for m, effect in result["contrasts"].items():
        print(m, effect["mean"], effect["low"], effect["high"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/028"))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--check-refits", action="store_true")
    args = parser.parse_args()
    if args.action == "run":
        run(args.out, args.jobs)
    verify(args.out, args.check_refits)


if __name__ == "__main__":
    main()
