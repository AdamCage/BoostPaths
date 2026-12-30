"""146. Native categorical CatBoost on the first repeated slot of experiment 143."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from research.confirm143 import bench
import numpy as np
import pandas as pd
from scipy.special import expit


ROOT = Path("results/146")
SEED = bench.OUTERS[0]
NATIVE = bench.origin.NATIVE
METHODS = (bench.OWN, "catboost", NATIVE)
ARTIFACTS = ("protocol.json", "runs.jsonl.gz")
TABLES = ("tasks", "means", "effects")
TIMES = ("cpu", "predict_cpu")
HASHES = ("curves_hash", "rounds_hash", "weights_hash")
FIELDS = {*bench.SHARED, *TIMES, *bench.METRICS, *HASHES, "components", "split_hash",
          "protocol", "seed", "model", "raw_hash", "pred_hash", "run_hash"}
encode, digest = bench.encode, bench.digest


def signature(training=False):
    p, stamp = bench.locked(training)
    tasks = [t for t in p["tasks"] if t in p["categorical_tasks"]]
    designs = {t: p["splits"][t][str(SEED)] for t in tasks}
    if (len(tasks) < 2 or set(tasks) != set(p["categorical_tasks"])
            or any(d["categorical"] < 1 for d in designs.values())):
        raise ValueError("Incomplete categorical panel")
    files = [Path("research/native146") / f for f in ("plan.md", "run.py")]
    return dict(prior=stamp, tasks=tasks, outer=SEED, seeds=list(bench.seeds(SEED)),
                model=NATIVE, designs=designs,
                files={p.as_posix(): bench.previous._source_hash(p) for p in files})


def freeze():
    if (any((ROOT / f).exists() for f in (*ARTIFACTS, "checksums.json", "report_checksums.json"))
            or any(ROOT.glob("*.part"))):
        raise FileExistsError("Keep the registered native control")
    p = signature(True)
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "protocol.json").open("xb") as file:
        file.write(encode(p))
    print(f"Registered {len(p['tasks'])} categorical tasks, {3*len(p['tasks'])} six-path fits.")


def locked(training=False):
    raw = (ROOT / "protocol.json").read_bytes()
    p = json.loads(raw)
    if p != signature(training):
        raise ValueError("Changed inputs or sources")
    return p, sha256(raw).hexdigest()


def warm():
    x = pd.DataFrame({"value": np.arange(128, dtype=float), "group": (np.arange(128) % 3).astype(str)})
    y = (np.arange(128) % 2).astype(np.int8)
    params = bench.origin.matched.configs("catboost", len(y), 7)[0]
    model, _ = bench.origin.matched.baselines._train("catboost", dict(params, cat_features=[1]), x, y, 2)
    model.predict(x.iloc[:3], prediction_type="RawFormulaVal", thread_count=1)


def hashes(parts):
    return {k: v for k, v in bench.hashes(parts, None).items() if k in HASHES}


def measure(data, meta, stamp):
    x, y, test, yt, cats, splits = data
    if not cats or len(cats) != meta["categorical"]:
        raise ValueError("Missing native categories")
    start = time.process_time()
    fitted = [bench.origin.fit(NATIVE, x, y, *splits[j], j, cat_features=cats)
              for j in bench.seeds(SEED)]
    model = bench.Average([m for m, _ in fitted])
    cpu = time.process_time()-start
    start = time.process_time()
    raw = bench.match.a._predict(model.decision_function, test)
    predict_cpu = time.process_time()-start
    np.testing.assert_allclose(model.predict_proba(test), np.column_stack((expit(-raw), expit(raw))),
                               rtol=0., atol=1e-12)
    parts, logits = [], []
    for j, (component, details) in zip(bench.seeds(SEED), fitted, strict=True):
        tr, val = splits[j]
        f = bench.match.a._predict(component.decision_function, test)
        logits.append(f)
        parts.append(dict(seed=j, n_inner=len(tr), n_valid=len(val), split_hash=digest(tr, val),
                          raw_hash=digest(f), **details, **bench.previous.metrics(f, yt)))
    np.testing.assert_array_equal(raw, np.mean(logits, axis=0, dtype=np.float64))
    if bench.origin.matched._native_hash(x, y, test, yt, cats) != meta["native_hash"]:
        raise ValueError("Changed native values or labels")
    row = dict(**{k: meta[k] for k in bench.SHARED}, seed=SEED, model=NATIVE, protocol=stamp,
               cpu=cpu, predict_cpu=predict_cpu, components=parts, raw_hash=digest(raw),
               split_hash=parts[0]["split_hash"], **hashes(parts), **bench.previous.metrics(raw, yt))
    row["run_hash"] = bench.checksum(bench.stable(row))
    return row


def design_check(row, meta):
    if (row["seed"] != SEED or any(row[k] != meta[k] for k in bench.SHARED)
            or row["outer"] != SEED or row["split_hash"] != meta["splits"][str(SEED)]
            or len(row["components"]) != 3):
        raise ValueError("Unpaired task, outer design or slot")
    for j, part in zip(bench.seeds(SEED), row["components"], strict=True):
        if (part["seed"] != j or part["split_hash"] != meta["splits"][str(j)]
                or [part["n_inner"], part["n_valid"]] != meta["counts"][str(j)]):
            raise ValueError("Different internal split")


def validate(row, meta, stamp):
    design_check(row, meta)
    if (set(row) != FIELDS or row["model"] != NATIVE or row["protocol"] != stamp
            or not bench.valid_score(row) or not all(0 <= row[k] < np.inf for k in TIMES)
            or any(row[k] != v for k, v in hashes(row["components"]).items())
            or row["run_hash"] != bench.checksum(bench.stable(row))):
        raise ValueError("Invalid native run")
    for p in row["components"]:
        if (set(p) != set(bench.PART) or not bench.valid_score(p)
                or not bench.previous._hash_ok(p["curves_hash"])
                or not bench.origin.matched._probabilities(p["weights"], 6)
                or len(p["rounds"]) != 6 or len(p["evaluated"]) != 6
                or not all(type(a) is int and type(b) is int and 1 <= a <= b <= 768
                           for a, b in zip(p["rounds"], p["evaluated"]))):
            raise ValueError("Invalid six-path metadata")


def audit(rows, p, stamp):
    if [r["task"] for r in rows] != p["tasks"]:
        raise ValueError("Incomplete or unordered native panel")
    for r in rows:
        validate(r, p["designs"][r["task"]], stamp)


def cache(task):
    return ROOT / (bench.checksum(task)+".part")


def execute(p, stamp, workers, saved=None):
    pending, records = {}, {}
    replay = saved is not None
    before = {r["task"]: r for r in saved or []}

    def finish():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            task = pending.pop(future)
            row = future.result()
            validate(row, p["designs"][task], stamp)
            if replay:
                bench.verify_replay(row, before[task])
            else:
                bench.atomic(cache(task), encode(dict(row=row, sha256=bench.checksum(row))))
            records[task] = row
            print(f"{len(records)} / {len(p['tasks'])}", flush=True)

    tasks = sorted(p["tasks"], key=lambda t: -p["designs"][t]["n_train"]*p["designs"][t]["features"])
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        for t in tasks:
            if not replay and cache(t).exists():
                entry = json.loads(cache(t).read_bytes())
                if entry["sha256"] != bench.checksum(entry["row"]):
                    raise ValueError("Changed cached measurement")
                validate(entry["row"], p["designs"][t], stamp)
                records[t] = entry["row"]
                continue
            while len(pending) >= workers+2:
                finish()
            meta, numeric, native = bench.prepare(t, SEED, True)
            del numeric
            if meta != p["designs"][t] or native is None:
                raise ValueError("Changed native design")
            pending[pool.submit(measure, native, meta, stamp)] = t
        while pending:
            finish()
    return [records[t] for t in p["tasks"]]


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in ARTIFACTS}


def read(p, stamp):
    if checksums() != json.loads((ROOT / "checksums.json").read_bytes()):
        raise ValueError("Changed native archive")
    with gzip.open(ROOT / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    audit(rows, p, stamp)
    return rows


def tables(rows, panel, p):
    index = {}
    for r in [*rows, *panel]:
        t, name = key = r["task"], r["model"]
        if t not in p["designs"] or name not in METHODS or r["outer"] != SEED or r["seed"] != SEED:
            continue
        if key in index:
            raise ValueError("Duplicate record")
        design_check(r, p["designs"][t])
        index[key] = r
    if set(index) != {(t, m) for t in p["tasks"] for m in METHODS}:
        raise ValueError("Missing reference fits")
    keep = ("task", "part", "model", "outer", "seed", "n_train", "n_test", "features",
            "groups", "categorical", *bench.METRICS, *TIMES)
    tasks = pd.DataFrame([{k: index[t, m][k] for k in keep} for t in p["tasks"] for m in METHODS])
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    scores = tasks.pivot(index="task", columns="model", values="logloss")
    tasks["delta"] = tasks.logloss-tasks.task.map(scores[NATIVE])
    means = tasks.groupby("model", as_index=False)[[*bench.METRICS, "rank", *TIMES, "delta"]].mean()
    effects = []
    for name in METHODS[:-1]:
        stats = bench.previous.paired(scores[name], scores[NATIVE], 1-.05/2)
        effects.append(dict(model=name, reference=NATIVE, tasks=len(scores), **stats))
    return dict(tasks=tasks, means=means, effects=pd.DataFrame(effects))


def report(rows, p, build):
    manifest = ROOT / "report_checksums.json"
    if build and manifest.exists():
        raise FileExistsError("Use --check for the existing report")
    links = dict(main=bench.checksums(), native=checksums())
    outputs = tables(rows, bench.read(), p)
    stamps = {}
    for name, frame in outputs.items():
        path = ROOT / (name+".csv")
        data = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if build and not path.exists():
            bench.atomic(path, data)
        if path.read_bytes() != data:
            raise ValueError("Changed report table")
        stamps[path.name] = sha256(data).hexdigest()
    if links != dict(main=bench.checksums(), native=checksums()):
        raise ValueError("Changed archives during reporting")
    blob = encode(dict(**links, tables=stamps))
    if build:
        bench.atomic(manifest, blob)
    elif manifest.read_bytes() != blob:
        raise ValueError("Changed report hashes")
    print(outputs["means"].round(6).to_string(index=False))
    print(outputs["effects"].round(6).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze", "build", "replay", "report", "check"):
        mode.add_argument("--"+flag, action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or (os.name == "nt" and args.workers > 61):
        parser.error("Use a positive worker count, at most 61 on Windows")
    if args.freeze:
        freeze()
        return
    training = args.build or args.replay
    p, stamp = locked(training)
    manifest = ROOT / "checksums.json"
    if args.build:
        if manifest.exists():
            raise FileExistsError("Use --replay to verify a completed run")
        saved = None
    else:
        saved = read(p, stamp)
        if args.report or args.check:
            report(saved, p, args.report)
            return
        if not training:
            print(f"Verified {len(saved)} native records.")
            return
    rows = execute(p, stamp, args.workers, saved)
    audit(rows, p, stamp)
    if locked(True) != (p, stamp):
        raise ValueError("Protocol changed during the run")
    if args.build:
        bench.atomic(ROOT/"runs.jsonl.gz", gzip.compress(b"".join(map(encode, rows)), mtime=0))
        bench.atomic(manifest, encode(checksums()))
        read(p, stamp)
        for task in p["tasks"]:
            cache(task).unlink()
    elif read(p, stamp) != saved:
        raise ValueError("Native archive changed during replay")
    print(f"Verified {len(rows)} native runs, {3*len(rows)} six-path fits.")


if __name__ == "__main__":
    main()
