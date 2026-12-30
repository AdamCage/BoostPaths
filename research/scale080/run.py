"""080. One fresh single-threaded interpreter per synthetic fit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.special import expit

from boostpaths.contrast import ContrastBoost
from boostpaths.pulse import PulsePath
from research.hybrid071.baselines import _configs, _train


ROOT = Path("results/080")
SEEDS = (80011, 80012, 80013)
SIZES = (10_000, 100_000, 1_000_000)
METHODS = ("pulse", "trees", "catboost", "lightgbm", "xgboost")
ROUNDS, TEST, P = 64, 100_000, 16
TIMINGS = ("cpu", "wall", "predict_cpu", "predict_wall",
           "pre_peak_mib", "fit_peak_mib", "peak_mib")


def digest(*arrays):
    h = sha256()
    for arr in arrays:
        h.update(str((arr.shape, arr.dtype.str)).encode())
        h.update(np.ascontiguousarray(arr).view("u1"))
    return h.hexdigest()


def probability(x):
    def sign(j, threshold=0.0):
        return np.where(x[:, j] > threshold, 1.0, -1.0)

    z = (x[:, 0] - x[:, 1] + x[:, 2] + x[:, 3]) / 2
    z += 0.85 * sign(4, 0.4) - 0.65 * sign(5, -0.6)
    z += 1.2 * sign(6) * sign(7) * sign(8)
    return expit(z)


def training(seed, n):
    x = np.random.default_rng([seed, 0]).normal(size=(n, P))
    y = (np.random.default_rng([seed, 1]).random(n) < probability(x)).astype(np.int8)
    return x, y


def testing(seed):
    x = np.random.default_rng([seed, 2]).normal(size=(TEST, P))
    return x, probability(x)


def peak_mib():
    """OS high-water mark, including all earlier phases of this process."""
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes.wintypes import DWORD, HANDLE

        class Counters(ct.Structure):
            _fields_ = [("cb", DWORD), ("page_fault_count", DWORD),
                        ("peak_working_set", ct.c_size_t), ("rest", ct.c_size_t * 7)]

        proc = ct.WinDLL("kernel32", use_last_error=True).GetCurrentProcess
        proc.restype = HANDLE
        read = ct.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        read.argtypes = [HANDLE, ct.POINTER(Counters), DWORD]
        counters = Counters()
        counters.cb = ct.sizeof(counters)
        if not read(proc(), ct.byref(counters), counters.cb):
            raise ct.WinError(ct.get_last_error())
        return counters.peak_working_set / 2**20
    import resource

    factor = 2**20 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / factor


def fit(method, seed, x, y, rounds):
    if method == "pulse":
        return PulsePath(random_state=seed, n_estimators=rounds).fit(x, y)
    if method == "trees":
        return ContrastBoost(depth=4, l2=6.0, policy="tree", random_state=seed,
                             n_estimators=rounds).fit(x, y)
    return _train(method, _configs(method, len(y), seed)[0], x, y, rounds)[0]


def logits(method, model, x):
    if method == "catboost":
        return model.predict(x, prediction_type="RawFormulaVal", thread_count=1)
    if method == "lightgbm":
        return model.predict(x, raw_score=True, num_threads=1)
    if method == "xgboost":
        return model.inplace_predict(x, predict_type="margin").astype(float)
    return model.decision_function(x)


def warm(method):
    x, y = training(41, 256)
    model = fit(method, 41, x, y, 4)
    logits(method, model, x[:64])
    if method == "pulse":
        model.explain(x[:2])


def timed(fn, *args):
    start = time.perf_counter()
    cpu = time.process_time()
    value = fn(*args)
    return value, time.process_time() - cpu, time.perf_counter() - start


def measure(method, seed, n):
    warm(method)
    gc.collect()
    x, y = training(seed, n)
    train_hash = digest(x, y)
    pre = peak_mib()
    model, cpu, wall = timed(fit, method, seed, x, y, ROUNDS)
    after_fit = peak_mib()
    del x, y
    gc.collect()
    test, p = testing(seed)
    z, pred_cpu, pred_wall = timed(logits, method, model, test)
    if z.shape != p.shape or not np.isfinite(z).all():
        raise ValueError("Invalid prediction")
    loss = float(np.mean(np.logaddexp(0, z) - p * z))
    oracle = float(np.mean(-p * np.log(p) - (1 - p) * np.log1p(-p)))
    row = dict(method=method, seed=seed, n_train=n, n_test=len(p), rounds=ROUNDS,
               pid=os.getpid(), cpu=cpu, wall=wall, predict_cpu=pred_cpu,
               predict_wall=pred_wall, pre_peak_mib=pre, fit_peak_mib=after_fit,
               logloss=loss, oracle=oracle, train_hash=train_hash,
               test_hash=digest(test, p), pred_hash=digest(z))
    if method == "pulse":
        (base, terms), _, elapsed = timed(model.explain, test[:256])
        error = float(np.max(np.abs(base + terms.sum(axis=1) - z[:256])))
        row.update(explain_n=len(terms), explain_wall=elapsed, max_error=error,
                   explain_hash=digest(np.array([base]), terms),
                   searches=sum(int(s.searched) for s in model.steps_),
                   chosen=sum(s.challenger is not None for s in model.steps_))
    row["peak_mib"] = peak_mib()
    return row


def isolated(job):
    child = subprocess.run(
        [sys.executable, "-m", "research.scale080.run", "--worker", *map(str, job)],
        capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if child.returncode:
        raise RuntimeError(f"{job} failed: {child.stderr}")
    return json.loads(child.stdout)


def protocol():
    files = ("research/scale080/plan.md", "research/scale080/run.py",
             "research/hybrid071/baselines.py", "env/regularization/uv.lock",
             *(f"src/boostpaths/{m}.py" for m in (
                 "contrast", "contrast_kernel", "direction_kernel", "pathcontrast", "pulse",
                 "pulse_kernel")))
    packages = ("numpy", "scipy", "scikit-learn", "numba", "catboost", "lightgbm", "xgboost")
    return dict(seeds=list(SEEDS), sizes=list(SIZES), methods=list(METHODS), rounds=ROUNDS,
                n_test=TEST, features=P, system=platform.platform(), python=platform.python_version(),
                versions={name: version(name) for name in packages},
                files={f: sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                       for f in files})


def jobs():
    return [(m, s, n) for s, n, m in product(SEEDS, SIZES, METHODS)]


def audit(rows):
    if [(r["method"], int(r["seed"]), int(r["n_train"])) for r in rows] != jobs():
        raise ValueError("Missing or repeated model")
    tests, training_sets = {}, {}
    for row in rows:
        s, n = int(row["seed"]), int(row["n_train"])
        if (int(row["rounds"]) != ROUNDS or int(row["n_test"]) != TEST
                or not 0 <= float(row["oracle"]) <= float(row["logloss"]) + 1e-12 < np.inf
                or not all(0 <= float(row[k]) < np.inf for k in TIMINGS)
                or not 0 < float(row["pre_peak_mib"]) <= float(row["fit_peak_mib"]) <= float(row["peak_mib"])):
            raise ValueError("Bad timings, memory or loss")
        for key in ("test_hash", "train_hash", "pred_hash"):
            if len(bytes.fromhex(row[key])) != 32:
                raise ValueError("Invalid digest")
        pair = row["test_hash"], float(row["oracle"])
        if (tests.setdefault(s, pair) != pair
                or training_sets.setdefault((s, n), row["train_hash"]) != row["train_hash"]):
            raise ValueError("Unpaired data")
        if row["method"] == "pulse":
            if (not 0 <= int(row["chosen"]) <= int(row["searches"]) <= ROUNDS
                    or int(row["explain_n"]) != 256 or len(bytes.fromhex(row["explain_hash"])) != 32
                    or not 0 <= float(row["max_error"]) <= 1e-9):
                raise ValueError("Invalid explanation or path")


def summary(rows):
    result = []
    for n, method in product(SIZES, METHODS):
        group = [r for r in rows if int(r["n_train"]) == n and r["method"] == method]
        out = dict(n_train=n, method=method, repeats=len(group))
        for k in TIMINGS:
            out[k] = statistics.median(float(r[k]) for r in group)
        for k in ("logloss", "oracle"):
            out[k] = statistics.mean(float(r[k]) for r in group)
        if method == "pulse":
            out["max_error"] = max(float(r["max_error"]) for r in group)
        result.append(out)
    return result


def csv_bytes(rows):
    import io

    raw = io.StringIO(newline="")
    writer = csv.DictWriter(raw, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return raw.getvalue().encode()


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest()
            for f in ("protocol.json", "runs.csv", "summary.csv")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.worker:
        method, seed, n = args.worker
        print(json.dumps(measure(method, int(seed), int(n)), allow_nan=False))
        return
    lock, trail = ROOT / "protocol.json", ROOT / "runs.csv"
    aggregate, manifest = ROOT / "summary.csv", ROOT / "checksums.json"
    if args.build:
        ROOT.mkdir(exist_ok=True, parents=True)
        if manifest.exists() or trail.exists():
            raise FileExistsError("Keep the existing measurements")
        if not lock.exists():
            lock.write_text(json.dumps(protocol(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    frozen, current = json.loads(lock.read_bytes()), protocol()
    if frozen["files"] != current["files"] or ((args.build or args.replay) and frozen != current):
        raise ValueError("Frozen sources or training environment changed")
    if not args.build:
        if json.loads(manifest.read_bytes()) != checksums():
            raise ValueError("Measurement checksum failure")
        with trail.open(encoding="utf-8", newline="") as f:
            saved = list(csv.DictReader(f))
        audit(saved)
        if aggregate.read_bytes() != csv_bytes(summary(saved)):
            raise ValueError("Summary mismatch")
        if not args.replay:
            print(f"Checked {len(saved)} measurements")
            return
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, row in enumerate(pool.map(isolated, jobs()), 1):
            rows.append(row)
            print(f"{i}/{len(jobs())} {row['method']} {row['n_train']}", flush=True)
    audit(rows)
    if frozen != protocol():
        raise ValueError("Source changed during measurement")
    if args.build:
        trail.write_bytes(csv_bytes(rows))
        aggregate.write_bytes(csv_bytes(summary(rows)))
        manifest.write_text(json.dumps(checksums(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        for old, row in zip(saved, rows, strict=True):
            for key in ("train_hash", "test_hash", "pred_hash", "explain_hash", "logloss", "oracle",
                        "max_error", "searches", "chosen"):
                if old[key] != str(row.get(key, "")):
                    raise ValueError(f"Replay mismatch for {key}")
        print(f"Reproduced {len(rows)} fits and predictions")


if __name__ == "__main__":
    main()
