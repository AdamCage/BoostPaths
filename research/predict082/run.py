"""082. Compare warmed predictions of identical 080 trajectories in fresh processes."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from research.scale080 import run as source
from boostpaths.compiled import compile_predictor
import numpy as np


ROOT = Path("results/082")
REPEATS = 6
METHODS = ("pulse", "trees")
TOL = 1e-10


def sources():
    with (source.ROOT / "runs.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    source.audit(rows)
    return {(r["method"], int(r["seed"]), int(r["n_train"])): r
            for r in rows if r["method"] in METHODS}


def protocol():
    frozen = json.loads((source.ROOT / "protocol.json").read_bytes())
    if source.protocol()["files"] != frozen["files"]:
        raise ValueError("080 changed")
    files = ("src/boostpaths/compiled.py", "research/predict082/plan.md",
             "research/predict082/run.py", "results/080/protocol.json", "results/080/runs.csv")
    return {f: sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in files}


def measure(method, seed, n):
    prior = sources()[method, seed, n]
    x, y = source.training(seed, n)
    if source.digest(x, y) != prior["train_hash"]:
        raise ValueError("Training data changed")
    model = source.fit(method, seed, x, y, source.ROUNDS)
    del x, y
    test, p = source.testing(seed)
    if source.digest(test, p) != prior["test_hash"]:
        raise ValueError("Test data changed")
    packed = compile_predictor(model)
    original = model.decision_function(test)
    fast = packed.decision_function(test)
    if source.digest(original) != prior["pred_hash"]:
        raise ValueError("Original model does not reproduce 080")
    error = float(np.max(np.abs(original - fast)))
    prob = float(np.max(np.abs(model.predict_proba(test) - packed.predict_proba(test))))
    if not (error <= TOL and prob <= TOL):
        raise ArithmeticError(f"Different logits or probabilities: {error}, {prob}")
    base = dict(method=method, seed=seed, n_train=n, n_test=len(test), packed_bytes=packed.nbytes_,
                logit_error=error, prob_error=prob, changed=int(((original > 0) != (fast > 0)).sum()),
                pred_hash=source.digest(original), packed_hash=source.digest(fast))
    packing = [source.timed(compile_predictor, model)[2] for _ in range(REPEATS)]
    rows = []
    for r in range(REPEATS):
        order = ["original", "compiled"]
        if (seed + r) % 2:
            order.reverse()
        row = dict(base, repeat=r, first=order[0], pack_wall=packing[r])
        for tag in order:
            predictor = model if tag == "original" else packed
            result, cpu, elapsed = source.timed(predictor.decision_function, test)
            row[tag + "_cpu"] = cpu
            row[tag + "_wall"] = elapsed
            if not np.array_equal(result, original if tag == "original" else fast):
                raise ValueError("Prediction changed between repetitions")
        rows.append(row)
    return rows


def isolated(job):
    proc = subprocess.run(
        [sys.executable, "-m", "research.predict082.run", "--worker", *map(str, job)],
        capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if proc.returncode:
        raise RuntimeError(f"{job} failed: {proc.stderr}")
    return json.loads(proc.stdout)


def summarize(rows):
    reference = sources()
    if len(rows) != len(reference) * REPEATS:
        raise ValueError("Incomplete panel")
    stats = []
    for (m, s, n), ref in reference.items():
        group = [r for r in rows if (r["method"], int(r["seed"]), int(r["n_train"])) == (m, s, n)]
        if [int(r["repeat"]) for r in group] != list(range(REPEATS)):
            raise ValueError("Unexpected repeats")
        for i, row in enumerate(group):
            expected = "compiled" if (s + i) % 2 else "original"
            if (row["first"] != expected or row["pred_hash"] != ref["pred_hash"]
                    or not 0 <= float(row["logit_error"]) <= TOL
                    or not 0 <= float(row["prob_error"]) <= TOL
                    or row["packed_hash"] != group[0]["packed_hash"]
                    or int(row["n_test"]) != source.TEST):
                raise ValueError("Invalid source or prediction")
        item = dict(method=m, n_train=n, seed=s)
        for field in ("original_wall", "compiled_wall", "original_cpu", "compiled_cpu", "pack_wall"):
            item[field] = median(float(r[field]) for r in group)
        item["speedup"] = item["original_wall"] / item["compiled_wall"]
        stats.append(item)
    result = []
    for n in source.SIZES:
        for method in METHODS:
            group = [r for r in stats if r["method"] == method and r["n_train"] == n]
            row = dict(method=method, n_train=n)
            for key in ("original_wall", "compiled_wall", "original_cpu", "compiled_cpu",
                        "pack_wall", "speedup"):
                row[key] = median(r[key] for r in group)
            result.append(row)
    return stats, result


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest()
            for f in ("protocol.json", "runs.csv", "pairs.csv", "summary.csv")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        method, seed, n = args.worker
        print(json.dumps(measure(method, int(seed), int(n)), allow_nan=False))
        return
    archive = ROOT / "runs.csv"
    lock, manifest = ROOT / "protocol.json", ROOT / "checksums.json"
    if args.build:
        ROOT.mkdir(exist_ok=True, parents=True)
        if archive.exists() or manifest.exists():
            raise FileExistsError("Keep the existing measurements")
        if not lock.exists():
            lock.write_bytes((json.dumps(protocol(), indent=2) + "\n").encode())
    if json.loads(lock.read_bytes()) != protocol():
        raise ValueError("Source mismatch")
    if args.build:
        rows = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            for group in pool.map(isolated, sources()):
                rows.extend(group)
                print(len(rows), group[0]["method"], group[0]["n_train"], flush=True)
        if json.loads(lock.read_bytes()) != protocol():
            raise ValueError("Sources changed during measurement")
        archive.write_bytes(source.csv_bytes(rows))
    else:
        if json.loads(manifest.read_bytes()) != checksums():
            raise ValueError("Checksum mismatch")
        with archive.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    for name, table in zip(("pairs", "summary"), summarize(rows), strict=True):
        path, data = ROOT / f"{name}.csv", source.csv_bytes(table)
        if args.build:
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f"{name} mismatch")
    if args.build:
        manifest.write_bytes((json.dumps(checksums(), indent=2) + "\n").encode())
    print(f"Checked {len(rows)} paired timings")


if __name__ == "__main__":
    main()
