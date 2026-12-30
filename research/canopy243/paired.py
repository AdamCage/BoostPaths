"""Post hoc paired test-loss sensitivity for 243. No search or row export.

The two tuning runs share the entire test set. Average the losses at each
fixed row first. The intervals condition on the trained fits and assume
independence between the available test clusters, not independent refits.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from io import StringIO
import json
from math import sqrt

from research.canopy243 import run
from research.canopy243 import data, race
import numpy as np
from scipy.special import expit
from scipy.stats import t as student


TASKS = ("year", "sgemm", "cook")
RIVALS = ("axis", "catboost", "lightgbm", "xgboost")
MODELS = ("canopy", *RIVALS)
OUTPUT = run.OUT / "paired.csv"
JOURNAL = run.OUT / "runs.jsonl"


def _selected(row):
    """Use only the single winner and the fixed full-data horizon."""
    d = row["details"]
    index, = d["indices"]
    rounds, = d["rounds"]
    trial = d["trials"][index]
    if (rounds != trial["rounds"] or d["weights"] != [1.] or
            index != min(range(len(d["trials"])), key=lambda i: d["trials"][i]["loss"])):
        raise ValueError("Invalid recorded selection")
    params = dict(trial["params"])
    if row["model"] not in RIVALS[1:]:
        if params["mode"] != row["model"] or params["n_estimators"] != run.CAP:
            raise ValueError("Invalid canopy path")
        params["n_estimators"] = rounds
    return rounds, params


def _identity(row):
    rounds, params = _selected(row)
    return (row["task"], row["model"], row["meta"]["data_hash"], rounds,
            json.dumps(params, sort_keys=True, allow_nan=False))


def _refit(row):
    task, seed, name = (row[k] for k in ("task", "seed", "model"))
    (x, y, test, yt, _, _, _), meta = data.load(task, seed)
    if meta != row["meta"]:
        raise ValueError((task, seed, name, "input changed"))
    rounds, params = _selected(row)
    if name in run.LIBS:
        fitted, _ = race.search.train(name, params, x, y, rounds, None, [])
        model = race.search.Ensemble(name, None, ((fitted, False),), [1.])
    else:
        model = run.CanopyBoost(**params).fit(x, y)
        if model.n_estimators_ != rounds:
            raise ValueError("Full horizon changed")
    raw = model.decision_function(test)
    scores = run.metrics(raw, yt)
    for k in ("pred_hash", "logloss", "brier", "auc"):
        if scores[k] != row[k]:
            raise ValueError((task, seed, name, "refit differs", k))
    probability = np.clip(expit(raw), 1.e-15, 1.-1.e-15)
    losses = -np.where(yt, np.log(probability), np.log1p(-probability))
    if losses.mean() != row["logloss"] or losses.shape != yt.shape:
        raise ValueError((task, seed, name, "individual losses"))
    return losses


def _clusters(task, test, yt):
    if task == "sgemm":
        ids = np.arange(len(test))
    elif task == "year":
        ids = data._profiles(test.copy())
    elif task == "cook":
        # Replay the archived neighborhood holdout and its label-free test order.
        x, y, _, held, blocks = data._cook(data.CACHE / data.SOURCES[task][0])
        selected = held[np.random.default_rng(data.TEST_SEED).permutation(len(held))]
        if not np.array_equal(test, x[selected]) or not np.array_equal(yt, y[selected]):
            raise ValueError("Cook test order changed")
        ids = blocks[selected]
    else:
        raise ValueError(task)
    unique, labels = np.unique(ids, return_inverse=True)
    if len(unique) != {"year": 51609, "cook": 55, "sgemm": 48320}[task]:
        raise ValueError((task, "cluster count"))
    return labels.reshape(-1)


def _contrast(task, rival, differences, groups):
    n = len(differences)
    if differences.shape != groups.shape or not np.isfinite(differences).all():
        raise ValueError("Invalid test-loss contrast")
    counts = np.bincount(groups)
    j = len(counts)
    if j < 2 or not counts.all():
        raise ValueError("Need at least two nonempty clusters")
    delta = differences.mean()
    sums = np.bincount(groups, weights=differences-delta)
    se = sqrt(j/(j-1)*np.sum(sums*sums))/n
    half, adj = (student.ppf(1.-.025/tests, j-1)*se for tests in (1, 12))
    # sum_{i outside g} d_i / (n-n_g) = delta - centered_sum_g / (n-n_g).
    leave = delta-sums/(n-counts)
    return dict(task=task, model="canopy", rival=rival, n=n, clusters=j, delta=delta,
                se=se, low=delta-half, high=delta+half, adjlow=delta-adj, adjhigh=delta+adj,
                loo_low=leave.min(), loo_high=leave.max())


def _read(blob):
    rows = {}
    for key, line in zip(run.keys(), blob.splitlines(), strict=True):
        row = json.loads(line)
        if (row["task"], row["seed"], row["model"]) != key:
            raise ValueError("Journal order changed")
        if row["task"] in TASKS and row["model"] in MODELS:
            rows[key] = row
    if len(rows) != 30:
        raise ValueError("Expected 30 fits")
    return rows


def analyze(workers):
    if not 1 <= workers <= 5:
        raise ValueError("Expected 1 to 5 workers")
    signature = json.loads((run.OUT / "protocol.json").read_bytes())
    if run.signature() != signature:
        raise ValueError("Changed protocol")
    blob = JOURNAL.read_bytes()
    rows = _read(blob)
    jobs = {}
    # Group across the two seeds only for identical data, parameters and
    # horizons. Equal predictions alone do not justify skipping a refit.
    for task in TASKS:
        for name in MODELS:
            for seed in data.SEEDS:
                row = rows[task, seed, name]
                donor = jobs.setdefault(_identity(row), row)
                if any(row[k] != donor[k] for k in ("pred_hash", "logloss", "brier", "auc")):
                    raise ValueError("Inconsistent equivalent fits")
    clusters, cache = {}, {}
    print(len(jobs), "distinct full-data refits for", len(rows), "archived models", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(_refit, row): key for key, row in jobs.items()}
        for task in TASKS:
            previous = None
            for seed in data.SEEDS:
                parts, meta = data.load(task, seed)
                if (any(rows[task, seed, name]["meta"] != meta for name in MODELS)
                        or previous is not None and meta["data_hash"] != previous):
                    raise ValueError((task, "unpaired outer test or training data"))
                if previous is None:
                    clusters[task] = _clusters(task, parts[2], parts[3])
                previous = meta["data_hash"]
                del parts
        for future in as_completed(pending):
            key = pending[future]
            cache[key] = future.result()
            print(len(cache), "verified", key[0], key[1], jobs[key]["seed"], flush=True)
    results = []
    for task in TASKS:
        averages = {}
        for name in MODELS:
            a, b = [cache[_identity(rows[task, s, name])] for s in data.SEEDS]
            averages[name] = (a+b)*.5
        for rival in RIVALS:
            row = _contrast(task, rival, averages["canopy"]-averages[rival], clusters[task])
            expected = sum(rows[task, s, "canopy"]["logloss"]-rows[task, s, rival]["logloss"]
                           for s in data.SEEDS)/2
            if abs(row["delta"]-expected) > 1.e-12:
                raise ValueError("Changed mean loss difference")
            results.append(row)
    if len(results) != 12 or JOURNAL.read_bytes() != blob or run.signature() != signature:
        raise ValueError("Incomplete panel or changing inputs")
    return results


def render(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return stream.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    if args.build and OUTPUT.exists():
        raise FileExistsError("Use --replay to verify the existing table")
    if args.replay and not OUTPUT.is_file():
        raise FileNotFoundError(OUTPUT)
    blob = render(analyze(args.workers))
    if args.build:
        with OUTPUT.open("xb") as file:
            file.write(blob)
    if OUTPUT.read_bytes() != blob:
        raise ValueError("Paired sensitivity changed")
    print("Verified 12 paired contrasts.")


if __name__ == "__main__":
    main()
