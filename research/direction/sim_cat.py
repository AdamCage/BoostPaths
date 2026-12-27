"""Calibrated and default CatBoost for the development simulations. Run in repo root."""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import catboost
import numpy as np
import scipy
import sklearn
from scipy.special import expit
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVIEW = HERE.parent / "strategy_review"
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REVIEW)]
from sim_data import WORLDS, draw, test_labels
from mixture import calibrate

RUNS = HERE / "sim_cat_runs.csv"
META = HERE / "sim_cat_meta.json"
KEYS = [(world, r, 128, 12) for world in WORLDS for r in range(32)]


def metadata():
    files = [Path(__file__), HERE / "sim_data.py", HERE / "sim_cat_plan.md", REVIEW / "mixture.py"]
    return dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, catboost=catboost.__version__,
                sha256_lf={f.name: sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                           for f in files})


def fit(x, y, xt, seed):
    model = catboost.CatBoostClassifier(
        random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False,
    ).fit(x, y)
    assert model.tree_count_ == 1000
    return model.predict(xt, prediction_type="RawFormulaVal", thread_count=1)


def predict(x, y, xt, folds, seed):
    start = time.perf_counter()
    if not folds:
        q = np.full(len(xt), (y.sum()+.5)/(len(y)+1.))
        sec = time.perf_counter()-start
        return q, q, sec, sec
    z = np.full(len(y), np.nan)
    for k, (a, v) in enumerate(folds):
        z[v] = fit(x[a], y[a], x[v], seed+k*8192)
    assert np.isfinite(z).all()
    checkpoint = time.perf_counter()
    scores = fit(x, y, xt, seed+3*8192)
    full = expit(scores)
    seconds_full = time.perf_counter()-checkpoint
    cal = calibrate(z, y, scores)
    return full, cal, time.perf_counter()-start, seconds_full


def metrics(q, prob, group, labels, name):
    assert np.all((q > 0) & (q < 1))
    ll = -prob*np.log(q)-(1-prob)*np.log1p(-q)
    bs = (q-prob)**2 + prob*(1-prob)
    observed = -np.where(labels, np.log(q), np.log1p(-q))
    return {name: ll.mean(), "bs_"+name: bs.mean(),
            "group_"+name: ll[group].mean() if group.any() else np.nan,
            "group_bs_"+name: bs[group].mean() if group.any() else np.nan,
            "obs_"+name: observed.mean(), "obs_bs_"+name: np.mean((q-labels)**2)}


def one(key):
    world, r, B, p = key
    x, y, xt, prob, group, folds, seed = draw(*key)
    with threadpool_limits(limits=1):
        full, cal, seconds, seconds_full = predict(x, y, xt, folds, seed)
    labels = test_labels(world, r, prob)
    row = dict(world=world, r=r, B=B, p=p, seed=seed, positives=int(y.sum()),
               minority=int(np.bincount(y, minlength=2).min()), fallback=int(not folds),
               n_group=int(group.sum()), test_rate=prob.mean(), seconds=seconds,
               seconds_full=seconds_full)
    for name, q in (("std_cal", cal), ("std_full", full)):
        row.update(metrics(q, prob, group, labels, name))
    return row


def read():
    rows = {}
    if RUNS.exists():
        with RUNS.open(encoding="utf-8", newline="") as src:
            for row in csv.DictReader(src):
                key = row["world"], int(row["r"]), int(row["B"]), int(row["p"])
                assert key in KEYS and key not in rows
                rows[key] = row
    return rows


def save(rows):
    temp = RUNS.with_suffix(".part")
    with temp.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(next(iter(rows.values()))), lineterminator="\n")
        writer.writeheader()
        for key in KEYS:
            if key in rows:
                writer.writerow(rows[key])
    temp.replace(RUNS)


def run(workers):
    assert catboost.__version__ == "1.2.10"
    info = metadata()
    if META.exists() or RUNS.exists():
        if json.loads(META.read_text(encoding="utf-8")) != info:
            raise RuntimeError("Checkpoint uses different sources or versions")
    else:
        META.write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    rows = read()
    start = time.perf_counter()
    remaining = [key for key in KEYS if key not in rows]
    print("Pending", len(remaining), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, key): key for key in remaining}
        for f in as_completed(futures):
            rows[futures[f]] = f.result()
            save(rows)
            if len(rows) % 16 == 0:
                print(len(rows), "/", len(KEYS), round(time.perf_counter()-start, 1), flush=True)
    assert set(read()) == set(KEYS) and metadata() == info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args().workers)
