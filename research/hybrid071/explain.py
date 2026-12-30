"""Reproduce the 071 explanation audit on the development panel only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from catboost import Pool
import numpy as np
import xgboost as xgb

from boostpaths.contrast import ContrastBoost
from . import baselines, data, run


SEEDS = (71031, 71034)
METHODS = ("split", "tree", *run.BASELINES)
RESULTS = Path("results/071")


def _records(path):
    if path.is_dir():
        for file in sorted(path.glob(f"*-{SEEDS[0]}-*.json")):
            yield json.loads(file.read_text(encoding="utf-8"))
    else:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def _jobs(path):
    tasks = [task for task, seed in run.jobs("development") if seed == SEEDS[0]]
    records = {}
    for row in _records(path):
        task, name = row["task"], row["model"]
        if row["seed"] != SEEDS[0] or task not in tasks or name not in METHODS:
            continue
        if (task, name) in records:
            raise ValueError(f"Duplicate record: {task}/{name}")
        records[task, name] = row
    missing = [(t, m) for t in tasks for m in METHODS if (t, m) not in records]
    if missing:
        raise ValueError(f"Missing original runs: {missing}")
    return [[records[t, m] for m in METHODS] for t in tasks]


def _refit(row, x, y, seed):
    name = row["model"]
    trial, = [t for t in row["trials"] if t["config"] == row["config"]]
    params = trial["params"].copy()
    if trial["rounds"] != row["rounds"]:
        raise ValueError("Inconsistent selected length")
    if name not in run.BASELINES:
        params["random_state"] = seed
        return ContrastBoost(**params, n_estimators=row["rounds"]).fit(x, y)
    if name == "catboost":
        params.update(random_seed=seed, thread_count=1)
    else:
        params["seed"] = seed
    model, _ = baselines._train(name, params, x, y, row["rounds"])
    return baselines._Classifier(name, model)


def _attributions(name, model, sample, reference):
    if name not in run.BASELINES:
        base, phi = model.explain(sample, reference=reference)
        margins = model.decision_function(sample)
        np.testing.assert_allclose(base, model.decision_function(reference[None, :])[0],
                                   atol=1e-10, rtol=0)
    else:
        native = model.model
        if name == "catboost":
            pool = Pool(sample, thread_count=1)
            contrib = native.get_feature_importance(pool, type="ShapValues", thread_count=1)
            margins = native.predict(pool, prediction_type="RawFormulaVal", thread_count=1)
        elif name == "lightgbm":
            contrib = native.predict(sample, pred_contrib=True, num_threads=1)
            margins = native.predict(sample, raw_score=True, num_threads=1)
        else:
            matrix = xgb.DMatrix(sample, nthread=1)
            contrib = native.predict(matrix, pred_contribs=True, approx_contribs=False)
            margins = native.predict(matrix, output_margin=True)
        phi, base = np.asarray(contrib, dtype=float)[:, :-1], contrib[:, -1]
    if phi.shape != sample.shape or not np.isfinite(phi).all():
        raise ArithmeticError(f"Invalid contributions: {name}")
    error = float(np.max(np.abs(base + phi.sum(axis=1) - margins)))
    if not np.isfinite(error) or error > (1e-4 if name == "xgboost" else 1e-9):
        raise ArithmeticError(f"Margin reconstruction failed: {name}, {error}")
    return phi, error


def _summarize(phi):
    mass = np.abs(phi)
    order = np.argsort(-mass, axis=1, kind="stable")
    ranked = np.take_along_axis(mass, order, axis=1)
    cumulative = ranked.cumsum(axis=1)
    valid = cumulative[:, -1] > 0
    if not valid.any():
        raise ArithmeticError("No row with nonzero attribution mass")
    count = 1 + np.sum(cumulative[valid] < 0.9 * cumulative[valid, -1:], axis=1)
    # Ignore rows with fewer than three active columns when comparing top threes.
    return float(count.mean()), int((~valid).sum()), order[:, :3], ranked[:, 2] > 0


def _compare(row, x, y, test, reference):
    name = row["model"]
    sample = test[:128]
    result = dict(task=row["task"], model=name, config=row["config"], rounds=row["rounds"],
                  n=len(sample), features=x.shape[1])
    groups, eligible = [], np.ones(len(sample), dtype=bool)
    for seed in SEEDS:
        model = _refit(row, x, y, seed)
        p = np.clip(model.predict_proba(test)[:, 1], 1e-15, 1 - 1e-15)
        pred_hash = run.digest(p)
        if seed == SEEDS[0] and pred_hash != row["pred_hash"]:
            raise AssertionError(f"Prediction mismatch: {row['task']}/{name}")
        phi, err = _attributions(name, model, sample, reference)
        n90, empty, top3, active = _summarize(phi)
        groups.append(top3)
        eligible &= active
        result.update({f"pred_hash_{seed}": pred_hash, f"max_error_{seed}": err,
                       f"zero_rows_{seed}": empty, f"n90_{seed}": n90,
                       f"fraction90_{seed}": n90 / x.shape[1]})
    common = np.any(groups[0][:, :, None] == groups[1][:, None, :], axis=2).sum(axis=1)
    result["top3_rows"] = int(eligible.sum())
    result["top3_overlap"] = float(common[eligible].mean() / 3) if eligible.any() else None
    return result, common, eligible


def _evaluate(rows):
    task = rows[0]["task"]
    x, y, test, yt = data.load_split(task, SEEDS[0])
    data_hash = run.digest(x, y, test, yt, *run.inner_split(x, SEEDS[0]))
    if any(row["data_hash"] != data_hash for row in rows):
        raise AssertionError(f"Data mismatch: {task}")
    reference = x.mean(axis=0)
    audit = [_compare(row, x, y, test, reference) for row in rows]
    # A model may assign nonzero contributions to only one or two columns.
    # Repeat the ranking comparison on the same eligible rows across all methods.
    shared = np.logical_and.reduce([active for _, _, active in audit])
    results = []
    for row, common, _ in audit:
        row["shared_top3_rows"] = int(shared.sum())
        row["shared_top3_overlap"] = float(common[shared].mean() / 3) if shared.any() else None
        results.append(row)
    print(f"{task}: {len(results)} matched prediction hashes", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RESULTS / "runs.jsonl.gz",
                        help="Compressed JSON lines archive or run.py cache directory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=RESULTS / "explanations.csv")
    args = parser.parse_args()
    jobs = _jobs(args.runs)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for group in pool.map(_evaluate, jobs) for row in group]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
