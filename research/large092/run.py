"""092. Six paths on the unused rows of four large 088 sources."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

from research.search090 import run as wider
from research.holdout088 import bench
from research.scale080.run import peak_mib
import numpy as np
import pandas as pd

SEED = 92011
OUT = Path("results/092")
CACHE = Path("outputs/large092")
TIMING = ("cpu", "seconds", "predict", "peak_mib", "pre_peak_mib")
PROTOCOL = OUT / "protocol.json"


def signature(training):
    from . import panel

    local = [Path("research/large092")/n for n in ("panel.py", "run.py", "plan.md")]
    local.append(Path("research/scale080/run.py"))
    return dict(seed=SEED, tasks=list(panel.tasks()), paths=wider.signature(training),
                sources={str(f.as_posix()): bench._source_hash(f) for f in local})


def prepare():
    from . import panel

    CACHE.mkdir(exist_ok=True, parents=True)
    data = {}
    for task in panel.tasks():
        x, y, test, yt = panel.load_split(task, SEED)
        train, val = bench.previous.split(x, y, SEED)
        if len(y)+len(yt) <= 30_000 or len(np.unique(yt)) != 2:
            raise ValueError(f"Incomplete data {task}")
        np.savez(CACHE/(task+".npz"), x=x, y=y, test=test, yt=yt)
        data[task] = dict(data_hash=bench.run.digest(x, y, test, yt), split_hash=bench.run.digest(train, val),
                          n_train=len(y), n_test=len(yt), features=x.shape[1])
        print(task, data[task], flush=True)
    return data


def single(task, name):
    bench.warm()
    with np.load(CACHE/(task+".npz"), allow_pickle=False) as data:
        x, y, test, yt = (data[key] for key in ("x", "y", "test", "yt"))
    before = peak_mib()
    cpu, start = time.process_time(), time.perf_counter()
    train, val = bench.previous.split(x, y, SEED)
    predict, details = wider.candidate(name, x, y, train, val, SEED)
    cpu, seconds = time.process_time()-cpu, time.perf_counter()-start
    start = time.perf_counter()
    two, six = predict(test)
    duration = time.perf_counter()-start
    peak = peak_mib()
    row = dict(task=task, model=name, two=bench.metrics(two, yt), six=bench.metrics(six, yt),
               raw_hash=bench.run.digest(two, six), data_hash=bench.run.digest(x, y, test, yt),
               split_hash=bench.run.digest(train, val), cpu=cpu, seconds=seconds, predict=duration,
               pre_peak_mib=before, peak_mib=peak, **details)
    print(bench._json(row).decode("utf-8").strip(), flush=True)


def isolated(job):
    p = subprocess.run([sys.executable, "-m", "research.large092.run", "--single", *job],
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{job} {p.stderr[-3000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def audit(rows, settings):
    tasks = settings["setup"]["tasks"]
    expected = {(t, m) for t in tasks for m in wider.MODELS}
    for r in rows:
        expected.remove((r["task"], r["model"]))
        ref = settings["data"][r["task"]]
        if (any(r[k] != ref[k] for k in ("data_hash", "split_hash"))
                or any(not np.isfinite(r[k]) or r[k] < 0 for k in TIMING)
                or len(r["weights"]) != 6 or min(r["weights"]) < 0
                or abs(sum(r["weights"])-1) > 1e-10
                or not all(1 <= a <= b <= 768 for a, b in zip(r["rounds"], r["evaluated"], strict=True))
                or len(r["rounds"]) != 6 or not bench._hash_ok(r["raw_hash"])):
            raise ValueError(r["task"], r["model"])
        for stage in ("two", "six"):
            v = r[stage]
            if not (0 <= v["logloss"] < np.inf and 0 <= v["brier"] <= 1 and
                    0 <= v["auc"] <= 1 and bench._hash_ok(v["pred_hash"])):
                raise ValueError("Invalid prediction")
    if expected:
        raise ValueError(f"Missing fits {expected}")


def report(rows, settings, build):
    audit(rows, settings)
    base = []
    for r in rows:
        sizes = settings["data"][r["task"]]
        base.append(dict(task=r["task"], model=r["model"], n_train=sizes["n_train"],
                         n_test=sizes["n_test"], features=sizes["features"],
                         **{s+"_"+m: r[s][m] for s in ("two", "six") for m in ("logloss", "brier", "auc")},
                         **{k: r[k] for k in TIMING}))
    tasks = pd.DataFrame(base)
    ref = tasks[tasks.model == "compact"].set_index("task")
    for s in ("two", "six"):
        tasks[s+"_delta"] = tasks.task.map(ref[s+"_logloss"]) - tasks[s+"_logloss"]
    means = tasks.groupby("model", as_index=False)[[k for k in tasks if k.startswith(
        ("two_", "six_")) or k in TIMING]].mean()
    for name, frame in (("means", means), ("tasks", tasks)):
        blob = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        f = OUT / (name+".csv")
        if build:
            f.write_bytes(blob)
        elif blob != f.read_bytes():
            raise ValueError(f"Changed table {name}")
    print(means.round(6).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze", "build", "replay"):
        mode.add_argument("--"+arg, action="store_true")
    mode.add_argument("--single", nargs=2)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.single:
        single(*args.single)
        return
    archive = OUT / "runs.jsonl"
    training = args.build or args.replay or args.freeze
    setup = signature(training)
    if args.freeze:
        with PROTOCOL.open("xb") as file:
            file.write(bench._json(dict(setup=setup, data=prepare())))
        return
    settings = json.loads(PROTOCOL.read_bytes())
    if settings["setup"] != setup:
        raise ValueError("Protocol changed")
    if not args.build:
        saved = list(map(json.loads, archive.read_bytes().splitlines()))
        report(saved, settings, False)
        if not args.replay:
            return
    if settings["data"] != prepare():
        raise ValueError("Data changed")
    jobs = [(t, m) for t in sorted(setup["tasks"], key=lambda t: -settings["data"][t]["n_train"])
            for m in wider.MODELS]
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(isolated, job) for job in jobs]
        for i, done in enumerate(as_completed(futures)):
            row = done.result()
            print(i+1, len(jobs), row["task"], row["model"], round(row["cpu"], 2), flush=True)
        rows = [f.result() for f in futures]
    audit(rows, settings)
    if setup != signature(True):
        raise ValueError("Protocol changed during fitting")
    if args.replay:
        for a, b in zip(rows, saved, strict=True):
            if any(a[k] != b[k] for k in a if k not in TIMING):
                raise ValueError("Replay mismatch")
        print(f"Verified {len(rows)} fits")
    else:
        report(rows, settings, True)
        archive.write_bytes(b"".join(map(bench._json, rows)))


if __name__ == "__main__":
    main()
