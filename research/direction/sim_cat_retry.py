"""Reproduce the simulation baseline with exact recovery after L-BFGS-B ABNORMAL."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import json
import time
from hashlib import sha256
from pathlib import Path

from sim_cat import (HERE, KEYS, META, ROOT, catboost, draw, expit, fit, metadata,
                     metrics, np, one, read, save, test_labels, threadpool_limits)
from boostpaths.direction_calibration import refine

RETRY = HERE / "sim_cat_failures.csv"
CHECK = HERE / "sim_cat_retry_meta.json"


def sources():
    paths = [Path(__file__), ROOT / "src/boostpaths/direction_calibration.py"]
    return dict(base=metadata(), sha256_lf={
        p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths})


def redo(key, message):
    """Same data, trees, objective and bounds. Recover the unique constrained optimum."""
    world, r, B, p = key
    x, y, xt, prob, group, folds, seed = draw(*key)
    assert len(folds) == 3
    with threadpool_limits(limits=1):
        start = time.perf_counter()
        z = np.full(len(y), np.nan)
        for k, (a, v) in enumerate(folds):
            z[v] = fit(x[a], y[a], x[v], seed+k*8192)
        assert np.isfinite(z).all()
        end_oof = time.perf_counter()
        scores = fit(x, y, xt, seed+3*8192)
        full = expit(scores)
        seconds_full = time.perf_counter()-end_oof
        a, b = refine(z, y)
        cal = expit(a*scores+b)
        seconds = time.perf_counter()-start
    error = expit(a*z+b)-y
    ga = error @ z+8*(a-1.)
    gb = error.sum()+8*b
    kkt = max(abs(gb), abs(ga) if a > 0 else max(0., -ga))
    assert a >= 0 and kkt < 1e-8
    labels = test_labels(world, r, prob)
    row = dict(world=world, r=r, B=B, p=p, seed=seed, positives=int(y.sum()),
               minority=int(np.bincount(y, minlength=2).min()), fallback=0,
               n_group=int(group.sum()), test_rate=prob.mean(), seconds=seconds,
               seconds_full=seconds_full)
    for name, q in (("std_cal", cal), ("std_full", full)):
        row.update(metrics(q, prob, group, labels, name))
    audit = dict(world=world, r=r, B=B, p=p, seed=seed, message=message.strip(),
                 slope=a, offset=b, slope_gradient=ga, offset_gradient=gb, kkt=kkt)
    return row, audit


def job(key):
    try:
        return one(key), None
    except AssertionError as error:
        if not str(error).startswith("ABNORMAL"):
            raise
        return redo(key, str(error))


def failures():
    if not RETRY.exists():
        return {}
    with RETRY.open(encoding="utf-8", newline="") as src:
        return {(row["world"], int(row["r"]), int(row["B"]), int(row["p"])): row
                for row in csv.DictReader(src)}


def save_failures(failed):
    temp = RETRY.with_suffix(".part")
    with temp.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(next(iter(failed.values()))), lineterminator="\n")
        writer.writeheader()
        for key in KEYS:
            if key in failed:
                writer.writerow(failed[key])
    temp.replace(RETRY)


def run(workers):
    assert catboost.__version__ == "1.2.10"
    info = sources()
    for path, meta in ((META, info["base"]), (CHECK, info)):
        if path.exists():
            assert json.loads(path.read_text(encoding="utf-8")) == meta
        else:
            path.write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    rows = read()
    failed = failures()
    pending = [key for key in KEYS if key not in rows]
    print("Pending", len(pending), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(job, key): key for key in pending}
        for f in as_completed(futures):
            key = futures[f]
            row, event = f.result()
            if event is not None:
                failed[key] = event
                save_failures(failed)
                print("Resolved", key, "KKT", event["kkt"], flush=True)
            rows[key] = row
            save(rows)
            if len(rows) % 16 == 0:
                print(len(rows), "/", len(KEYS), flush=True)
    assert set(read()) == set(KEYS) and sources() == info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args().workers)
