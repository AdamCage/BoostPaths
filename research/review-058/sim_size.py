"""Exploratory size audit, 056/057. Read archived losses and refit CatBoost at n=128.

Run in env/regularization with PYTHONPATH=src. Only writes size_sim.csv.
"""
import csv
import gzip
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, Pool

from boostpaths import risk_worlds as w

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1] / "results"


def count_cat(job):
    stage, world, r, seed, checks = job
    data = w.draw(world, r, series=100 * (stage - 56))
    y = data.y[:128]
    rows = []
    for j, d in enumerate(w.DIMS):
        x = data.x[:128, :d]
        # Match risk_controls._trees and confirm all paired archive scores.
        if y.min() != y.max():
            model = CatBoostClassifier(
                loss_function="Logloss", boost_from_average=True, learning_rate=.07,
                iterations=80, grow_policy="SymmetricTree", depth=3, border_count=15,
                boosting_type="Plain", bootstrap_type="No", random_strength=1., l2_leaf_reg=3.,
                leaf_estimation_method="Newton", leaf_estimation_iterations=1, random_seed=seed,
                thread_count=1, verbose=False, allow_writing_files=False,
            ).fit(x, y)
            pool = Pool(np.asarray(data.query[:, :d], dtype=np.float32), thread_count=1)
            leaves = model.get_tree_leaf_counts()
            weights = model.get_leaf_weights()
            assert np.all(np.isin(leaves, [1, 2, 4, 8]))
            assert weights.size == leaves.sum()
        else:
            leaves = weights = np.array([])
        for i, t in enumerate(w.STEPS):
            nt = min(t, len(leaves))
            stored = int(leaves[:nt].sum())
            npos = int(np.sum(weights[:stored] > 0))
            predicates = int(np.log2(leaves[:nt]).sum())
            if nt:
                z = model.predict(pool, ntree_end=nt, prediction_type="RawFormulaVal",
                                  thread_count=1)
                assert weights[:stored].sum() == nt*128
            else:
                p = (y.sum()+.5) / 129
                z = np.full(w.TEST, np.log(p/(1-p)))
            err = abs(w.expected(data.prob, z) - checks[i, j])
            assert err < 1e-12, (stage, world, r, d, t, err)
            rows.append((i, j, nt, stored, npos, predicates, err))
    return rows


def read(stage):
    cube, jobs = {}, []
    with gzip.open(ROOT / f"0{stage}/histories.jsonl.gz") as file:
        for block in map(json.loads, file):
            world, r = block["world"], block["repeat"]
            wi = w.WORLDS.index(world)
            checks = np.full((4, 2), np.nan)
            for row in block["rows"]:
                if row["n"] != 128:
                    continue
                name, step = row["method"], row["step"]
                j = w.DIMS.index(row["d"])
                if name == "cat_random":
                    checks[w.STEPS.index(step), j] = row["loss"]
                    seed = row["seed"]
                if (name, step) not in cube:
                    cube[name, step] = np.full((6, 64, 2, 5), np.nan)
                if "trees" in row:
                    cube[name, step][wi, r, j] = (row["loss"], row["trees"], row["leaves"],
                                                   row["leaves"], row["splits"])
                else:
                    cube[name, step][wi, r, j, 0] = row["loss"]
            assert np.isfinite(checks).all()
            jobs.append((stage, world, r, seed, checks))
    assert len(jobs) == 384
    assert all(np.isfinite(v[..., 0]).all() for v in cube.values())
    return cube, jobs


def comparison(model, ref, suffix):
    m, c = model[..., 0].mean(axis=-1), ref[..., 0].mean(axis=-1)
    ratio = m.mean() / c.mean()
    residual = (m-ratio*c)/c.mean()
    se = math.sqrt(residual.var(axis=1, ddof=1).sum()/64) / 6
    return {f"{key}_{suffix}": x for key, x in (
        ("gap_pct", 100*(ratio-1)), ("se_pct", 100*se),
        ("upper95_pct", 100*(ratio-1 + 1.6448536269514722*se)),
        ("within_001", bool(ratio <= 1.0001)), ("within_005", bool(ratio <= 1.0005)),
    )}


def audit(stage, pool):
    cube, jobs = read(stage)
    err = 0.
    for job, results in zip(jobs, pool.map(count_cat, jobs, chunksize=4), strict=True):
        wi, r = w.WORLDS.index(job[1]), job[2]
        for i, j, nt, stored, npos, predicates, e in results:
            cube["cat_random", w.STEPS[i]][wi, r, j, 1:] = (nt, stored, npos, predicates)
            err = max(err, e)
    print(stage, "max CatBoost loss discrepancy", err, flush=True)
    averages = {k: a.mean(axis=(0, 1, 2)) for k, a in cube.items()}
    assert min(averages, key=lambda k: averages[k][0]) == ("cat_random", 80)
    rows = []
    for (name, step), scores in cube.items():
        loss, trees, leaves, occupied, predicates = averages[name, step]
        line = dict(stage=stage, n=128, method=name, step=step, loss=loss)
        if np.isfinite(leaves):
            line.update(trees=trees, stored=leaves, occupied=occupied, predicates=predicates)
            for j, field in ((2, "stored"), (3, "occupied"), (4, "predicates")):
                line[f"front_{field}"] = not any(
                    (a[0] <= loss and a[j] <= averages[name, step][j] and
                     (a[0] < loss or a[j] < averages[name, step][j]))
                    for a in averages.values())
                for t in (40, 80):
                    line[f"save_{field}_cat{t}_pct"] = 100 * (
                        1 - averages[name, step][j]/averages["cat_random", t][j])
        for t in (40, 80):
            line.update(comparison(scores, cube["cat_random", t], f"cat{t}"))
        rows.append(line)
    return rows


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [r for s in (56, 57) for r in audit(s, pool)]
    with (DIR / "size_sim.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
