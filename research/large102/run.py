"""102. Six new large sources. One fresh process per task and method."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

from research.holdout100 import bench
from research.scale080.run import peak_mib
from . import panel
import numpy as np
import pandas as pd

SEED = 102011
OUT = Path("results/102")
CACHE = Path("outputs/large102")
PROTOCOL = OUT / "protocol.json"
ARCHIVE = OUT / "runs.jsonl"
TIMING = ("cpu", "seconds", "predict", "pre_peak_mib", "peak_mib")
METRICS = ("logloss", "brier", "auc")
encode = bench.previous._json
digest = bench.run.digest


def setup(training):
    local = [Path("research/large102")/n for n in ("panel.py", "run.py", "plan.md")]
    local.append(Path("research/scale080/run.py"))
    return dict(seed=SEED, tasks=list(panel.tasks()), methods=list(bench.METHODS),
                protocol100=bench.locked(training)[1],
                files={p.as_posix(): bench.previous._source_hash(p) for p in local})


def identity(x, y, test, yt, train, val):
    if (len(train) <= 16384 or not np.array_equal(np.unique(yt), [0, 1])
            or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError("Invalid large split")
    return dict(data_hash=digest(x, y, test, yt), split_hash=digest(train, val),
                n_train=len(y), n_test=len(yt), features=x.shape[1], n_inner=len(train))


def prepare():
    CACHE.mkdir(exist_ok=True, parents=True)
    data = {}
    for task in panel.tasks():
        x, y, test, yt = panel.load_split(task, SEED)
        train, val = bench.previous.split(x, y, SEED)
        data[task] = identity(x, y, test, yt, train, val)
        np.savez(CACHE/(task+".npz"), x=x, y=y, test=test, yt=yt)
        print(task, len(y), len(yt), len(train), flush=True)
    return data


def single(task, name):
    settings = json.loads(PROTOCOL.read_bytes())
    if task not in panel.tasks() or name not in bench.METHODS or settings["setup"] != setup(True):
        raise ValueError("Unregistered fit")
    with np.load(CACHE/(task+".npz"), allow_pickle=False) as data:
        x, y, test, yt = (data[key] for key in ("x", "y", "test", "yt"))
    train, val = bench.previous.split(x, y, SEED)
    meta = identity(x, y, test, yt, train, val)
    if meta != settings["data"][task]:
        raise ValueError("Changed inputs")
    bench.warm()
    before = peak_mib()
    cpu, start = time.process_time(), time.perf_counter()
    model, details = bench.fit(name, x, y, train, val, SEED)
    cpu, seconds = time.process_time()-cpu, time.perf_counter()-start
    start = time.perf_counter()
    raw = np.asarray(model.decision_function(test), dtype=np.float64)
    duration = time.perf_counter()-start
    peak = peak_mib()
    if raw.shape != yt.shape or not np.isfinite(raw).all():
        raise ValueError("Invalid logits")
    row = dict(task=task, model=name, **meta, raw_hash=digest(raw),
               cpu=cpu, seconds=seconds, predict=duration, pre_peak_mib=before, peak_mib=peak,
               **details, **bench.previous.metrics(raw, yt))
    print(encode(row).decode("utf-8").strip(), flush=True)


def isolated(job):
    p = subprocess.run([sys.executable, "-m", "research.large102.run", "--single", *job],
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{job} {p.stderr[-3000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def audit(rows, settings):
    tasks = settings["setup"]["tasks"]
    expected = {(t, m) for t in tasks for m in bench.METHODS}
    for r in rows:
        key = r["task"], r["model"]
        if key not in expected:
            raise ValueError("Unknown or duplicate result")
        expected.remove(key)
        ref = settings["data"][r["task"]]
        if (any(r[k] != v for k, v in ref.items())
                or any(not 0 <= r[k] < np.inf for k in TIMING)
                or not bench._probabilities(r["weights"], 6)
                or len(r["rounds"]) != 6 or len(r["evaluated"]) != 6
                or not all(1 <= a <= b <= 768 for a, b in zip(r["rounds"], r["evaluated"]))
                or not all(bench.previous._hash_ok(r[k]) for k in ("curves_hash", "pred_hash", "raw_hash"))
                or not (0 <= r["logloss"] < np.inf and 0 <= r["brier"] <= 1 and 0 <= r["auc"] <= 1)):
            raise ValueError(f"Invalid record {key}")
        if r["model"] == "tail" and (not bench.previous._hash_ok(r["tail_hash"])
                                     or not 0 <= r["gap"] < np.inf or not 0 <= r["iterations"] <= 48):
            raise ValueError("Invalid solver diagnostics")
    if expected:
        raise ValueError(f"Missing fits {expected}")


def tables(rows, settings):
    audit(rows, settings)
    base = ["task", "model", "n_train", "n_test", "features", *METRICS]
    tasks = pd.DataFrame(rows)[base+list(TIMING)].copy()
    tasks.insert(len(base), "rank", tasks.groupby("task").logloss.rank())
    ref = tasks[tasks.model == "tail"].set_index("task")
    tasks["delta"] = tasks.task.map(ref.logloss) - tasks.logloss
    means = tasks.groupby("model", as_index=False)[[*METRICS, "rank", *TIMING, "delta"]].mean()
    return dict(tasks=tasks, means=means)


def report(rows, settings, build):
    result = tables(rows, settings)
    for name, frame in result.items():
        blob = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        f = OUT / (name+".csv")
        if build:
            f.write_bytes(blob)
        elif blob != f.read_bytes():
            raise ValueError(f"Changed table {name}")
    print(result["means"].round(6).to_string(index=False))


def checksums():
    return {f: sha256((OUT/f).read_bytes()).hexdigest()
            for f in ("protocol.json", ARCHIVE.name, "means.csv", "tasks.csv")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze", "build", "replay"):
        mode.add_argument("--"+arg, action="store_true")
    mode.add_argument("--single", nargs=2)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 17))
    args = parser.parse_args()
    if args.single:
        single(*args.single)
        return
    signature = setup(args.build or args.replay or args.freeze)
    manifest = OUT/"checksums.json"
    if args.freeze:
        OUT.mkdir(exist_ok=True, parents=True)
        if manifest.exists() or ARCHIVE.exists() or PROTOCOL.exists():
            raise FileExistsError("Keep the existing protocol")
        record = dict(setup=signature, data=prepare())
        with PROTOCOL.open("xb") as file:
            file.write(encode(record))
        return
    settings = json.loads(PROTOCOL.read_bytes())
    if settings["setup"] != signature:
        raise ValueError("Protocol changed")
    if args.build:
        if manifest.exists() or ARCHIVE.exists():
            raise FileExistsError("Use --replay to verify a completed run")
    else:
        if json.loads(manifest.read_bytes()) != checksums():
            raise ValueError("Changed result hashes")
        saved = list(map(json.loads, ARCHIVE.read_bytes().splitlines()))
        report(saved, settings, False)
        if not args.replay:
            return
    if settings["data"] != prepare():
        raise ValueError("Data changed")
    jobs = [(t, m) for t in sorted(signature["tasks"], key=lambda t: -settings["data"][t]["n_train"])
            for m in bench.METHODS]
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(isolated, job) for job in jobs]
        for i, done in enumerate(as_completed(futures)):
            row = done.result()
            print(i+1, len(jobs), row["task"], row["model"], round(row["cpu"], 2), flush=True)
        rows = [f.result() for f in futures]
    audit(rows, settings)
    if signature != setup(True) or settings != json.loads(PROTOCOL.read_bytes()):
        raise ValueError("Protocol changed during fitting")
    if args.replay:
        for a, b in zip(rows, saved, strict=True):
            if {k:v for k,v in a.items() if k not in TIMING} != {k:v for k,v in b.items() if k not in TIMING}:
                raise ValueError("Replay mismatch")
        print(f"Verified {len(rows)} fits")
    else:
        report(rows, settings, True)
        ARCHIVE.write_bytes(b"".join(map(encode, rows)))
        manifest.write_bytes(encode(checksums()))


if __name__ == "__main__":
    main()
