"""Repeat the 071 explanation audit with both paths and their frozen logit weights."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

# These imports set single-thread limits before the numerical libraries load.
from research.hybrid071 import explain as audit, baselines, data, run as old
from . import run
from .controls import _Control

from boostpaths.contrast import ContrastBoost
from boostpaths.pathcontrast import PathContrastBoost
from catboost import Pool
import numpy as np
import xgboost as xgb


RESULTS = Path("results/072")
SEEDS = audit.SEEDS


def _jobs(source, previous):
    # The 071 digest includes all training and test rows in order and the inner split.
    original = {group[0]["task"]: group[0]["data_hash"] for group in audit._jobs(previous)}
    by_task = {task: {} for task in original}
    for row in audit._records(source):
        task, name = row["task"], row["model"]
        if row.get("stage", "pilot") != "pilot" or row["seed"] != SEEDS[0]:
            continue
        if task not in by_task or name not in run.METHODS:
            continue
        if name in by_task[task]:
            raise ValueError(f"Duplicate record: {task}/{name}")
        if row["data_hash"] != original[task]:
            raise AssertionError(f"071 and 072 data differ: {task}/{name}")
        by_task[task][name] = row
    missing = [(task, m) for task, records in by_task.items() for m in run.METHODS if m not in records]
    if missing:
        raise ValueError(f"Missing 072 records: {missing}")
    return [[records[m] for m in run.METHODS] for records in by_task.values()]


def _refit(row, seed, x, y, inner_size, tree_cache):
    name = row["model"]
    rounds = row["rounds"]
    weights = np.asarray(row["weights"], dtype=float)
    if weights.shape != (2,) or np.any(weights < 0) or not np.isclose(weights.sum(), 1, atol=1e-10, rtol=0):
        raise ValueError(f"Invalid logit weights: {name}")
    if name in old.BASELINES:
        configs = baselines._configs(name, inner_size, seed)
        paths = tuple(baselines._train(name, params, x, y, length)[0]
                      for params, length in zip(configs, rounds, strict=True))
        return _Control(name, paths, weights)

    # Rebuild the fitted pair directly. Calling fit on the wrapper would tune again.
    pair = PathContrastBoost(policy="tree" if name == "trees" else "split",
                             penalty=0.5 if name == "soft" else 2.04, random_state=seed)
    first, second = rounds
    key = (seed, first)
    if key not in tree_cache:
        tree_cache[key] = ContrastBoost(n_estimators=first, depth=6, l2=3.0, policy="tree",
                                        random_state=seed).fit(x, y)
    alternative = ContrastBoost(n_estimators=second, depth=4, l2=6.0, policy=pair.policy,
                                penalty=pair.penalty, random_state=seed).fit(x, y)
    pair.estimators_ = [tree_cache[key], alternative]
    pair.rounds_, pair.weights_ = np.asarray(rounds), weights
    pair.classes_, pair.n_features_in_ = alternative.classes_, x.shape[1]
    return pair


def _explain(name, model, sample, reference):
    if name not in old.BASELINES:
        return audit._attributions(name, model, sample, reference)
    # Keep the library's last column to check the actual two-path reconstruction.
    summed = np.zeros((len(sample), sample.shape[1] + 1), dtype=float)
    for weight, native in zip(model.weights, model.models, strict=True):
        if name == "catboost":
            values = native.get_feature_importance(Pool(sample, thread_count=1),
                                                   type="ShapValues", thread_count=1)
        elif name == "lightgbm":
            values = native.predict(sample, pred_contrib=True, num_threads=1)
        else:
            values = native.predict(xgb.DMatrix(sample, nthread=1), pred_contribs=True,
                                    approx_contribs=False)
        summed += weight * np.asarray(values, dtype=float)
    error = float(np.max(np.abs(summed.sum(axis=1) - model.decision_function(sample))))
    if not np.isfinite(error) or error > (1e-4 if name == "xgboost" else 1e-9):
        raise ArithmeticError(f"Margin reconstruction failed: {name}, {error}")
    return summed[:, :-1], error


def _compare(row, x, y, test, reference, inner_size, tree_cache):
    name = row["model"]
    sample = test[:128]
    result = dict(task=row["task"], model=name, n=len(sample), features=x.shape[1],
                  rounds_0=row["rounds"][0], rounds_1=row["rounds"][1],
                  weight_0=row["weights"][0], weight_1=row["weights"][1])
    groups, eligible = [], np.ones(len(sample), dtype=bool)
    for seed in SEEDS:
        model = _refit(row, seed, x, y, inner_size, tree_cache)
        pred_hash = old.digest(np.clip(model.predict_proba(test)[:, 1], 1e-15, 1 - 1e-15))
        if seed == SEEDS[0] and pred_hash != row["pred_hash"]:
            raise AssertionError(f"Prediction mismatch: {row['task']}/{name}")
        phi, error = _explain(name, model, sample, reference)
        n90, empty, top3, active = audit._summarize(phi)
        groups.append(top3)
        eligible &= active
        result.update({f"pred_hash_{seed}": pred_hash, f"max_error_{seed}": error,
                       f"zero_rows_{seed}": empty, f"n90_{seed}": n90,
                       f"fraction90_{seed}": n90 / x.shape[1]})
    common = np.any(groups[0][:, :, None] == groups[1][:, None, :], axis=2).sum(axis=1)
    result["top3_rows"] = int(eligible.sum())
    result["top3_overlap"] = float(common[eligible].mean() / 3) if eligible.any() else None
    return result, common, eligible


def _evaluate(rows):
    task = rows[0]["task"]
    x, y, test, yt = data.load_split(task, SEEDS[0])
    train, val = old.inner_split(x, SEEDS[0])
    if old.digest(x, y, test, yt, train, val) != rows[0]["data_hash"]:
        raise AssertionError(f"Data mismatch: {task}")
    reference, cache = x.mean(axis=0), {}
    comparisons = [_compare(row, x, y, test, reference, len(train), cache) for row in rows]
    shared = np.logical_and.reduce([active for _, _, active in comparisons])
    results = []
    for row, common, _ in comparisons:
        row["shared_top3_rows"] = int(shared.sum())
        row["shared_top3_overlap"] = float(common[shared].mean() / 3) if shared.any() else None
        results.append(row)
    print(f"{task}: {len(results)} matched prediction hashes", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RESULTS / "runs.jsonl.gz")
    parser.add_argument("--previous", type=Path, default=audit.RESULTS / "runs.jsonl.gz")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--output", type=Path, default=RESULTS / "explanations.csv")
    args = parser.parse_args()
    jobs = _jobs(args.runs, args.previous)
    with ProcessPoolExecutor(args.workers) as pool:
        outputs = [record for group in pool.map(_evaluate, jobs) for record in group]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=outputs[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(outputs)


if __name__ == "__main__":
    main()
