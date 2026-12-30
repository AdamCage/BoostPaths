"""108. Apply the fixed local pair rule to each matched six-path library."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import sha256
import json
from pathlib import Path
import time

from research.local106 import run as parent
from research.holdout100 import bench
from research.sparse072.controls import _Control
from boostpaths.local_pair import Neighborhood, SIZES, choose, pairs
import numpy as np
import pandas as pd


OUT = Path("results/108")
GEO = ("waterpoint", "firebrigade", "tornado", "junction", "altfuel", "sftrees")
ELIGIBLE = (*GEO, "diamonds", "jfk")
METHODS = ("local", *parent.LIBS)
METRICS = parent.METRICS
TABLES = ("fits", "tasks", "means")
FILES = ("protocol.json", "runs.jsonl", *(k+".csv" for k in TABLES))
encode = parent.encode
digest = parent.digest


def expected_splits():
    return {(task, seed) for task in ELIGIBLE for seed in
            (bench.SEEDS if task in GEO[:4] else (parent.large.SEED,))}


def archive(training):
    """Verify all 106 tables and the two earlier control archives, without fitting."""
    if parent.setup(training) != json.loads(parent.PROTOCOL.read_bytes()):
        raise ValueError("Changed source protocol")
    rows = list(map(json.loads, parent.ARCHIVE.read_bytes().splitlines()))
    tables = parent.tables(rows)
    for k, table in tables.items():
        if csv(table) != (parent.OUT / (k+".csv")).read_bytes():
            raise ValueError("Changed source table")
    records = {(r["task"], r["seed"]): r for r in rows}
    if (len(rows) != len(records) or len(records) != 84
            or {k for k, r in records.items() if r["pairs"]} != expected_splits()):
        raise ValueError("Unexpected coverage for 106")
    ref = parent.reference()
    for (task, seed), local in records.items():
        baseline = ref[task, seed, local["base"]]
        for name in parent.LIBS:
            row = ref[task, seed, name]
            if (any(row[k] != baseline[k] for k in ("data_hash", "split_hash", "n_train", "n_test"))
                    or not bench._probabilities(row["weights"], 6)
                    or len(row["rounds"]) != 6 or len(row["evaluated"]) != 6
                    or not all(1 <= a <= b <= 768 for a, b in zip(row["rounds"], row["evaluated"]))):
                raise ValueError("Incompatible library fit")
    return records, ref


def signature():
    source = [Path("research/control108") / f for f in ("plan.md", "run.py")]
    source += [Path("src/boostpaths/group_tail.py")]
    saved = [parent.PROTOCOL, parent.ARCHIVE, *(parent.OUT / (k+".csv") for k in TABLES)]
    return dict(models=list(parent.LIBS), geo=list(GEO), splits=[list(k) for k in sorted(expected_splits())],
                files={p.as_posix(): bench.previous._source_hash(p) for p in source},
                archive={p.as_posix(): sha256(p.read_bytes()).hexdigest() for p in saved})


def freeze():
    if (any((OUT / f).exists() for f in (*FILES, "checksums.json")) or any(OUT.glob("*.part"))):
        raise FileExistsError("Keep the existing protocol and results")
    archive(True)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "protocol.json").open("xb") as file:
        file.write(encode(signature()))
    print("Frozen 16 splits, 3 libraries and the archives of 106, 100 and 102.")


def locked(training):
    blob = (OUT / "protocol.json").read_bytes()
    if json.loads(blob) != signature():
        raise ValueError("Protocol changed")
    return (*archive(training), sha256(blob).hexdigest())


def refit(name, settings, x, y, rounds, weights):
    paths = tuple(bench.baselines._train(name, p, x, y, int(n))[0]
                  for p, n in zip(settings, rounds, strict=True))
    return _Control(name, paths, np.asarray(weights, dtype=float))


def fit(name, seed, x, y, train, val, rounds, weights):
    """The search and both refits only receive outer training data."""
    settings = bench.configs(name, len(train), seed)
    a, b = x[train], y[train]
    candidates = pairs(a)
    if not candidates:
        raise ValueError("Unexpected ineligible split")
    inner = refit(name, settings, a, b, rounds, weights)
    f = inner.decision_function(a)
    vf = inner.decision_function(x[val])
    del inner
    selected = choose(candidates, a, b, f, x[val], y[val], vf)
    selected["pair"] = list(selected["pair"])
    full = refit(name, settings, x, y, rounds, weights)
    index = None
    if selected["bound"] > selected["threshold"]:
        index = Neighborhood(x[:, selected["pair"]], y, full.decision_function(x))
    return full, index, dict(pairs=len(candidates), active=index is not None, selected=selected,
                             inner_hash=digest(f, vf))


def measure(key, inputs, rounds, weights, stamp):
    task, seed, name = key
    x, y, test, yt, train, val = inputs
    start = time.process_time()
    full, index, info = fit(name, seed, x, y, train, val, rounds, weights)
    cpu = time.process_time()-start
    base = full.decision_function(test)
    scores = base
    if index is not None:
        s = info["selected"]
        scores = base+s["multiplier"]*index.evaluate(test[:, s["pair"]], [s["k"]])[:, 0]
    if not np.isfinite(scores).all() or not np.isfinite(base).all():
        raise ValueError("Nonfinite test scores")
    orig = dict(raw_hash=digest(base), **bench.previous.metrics(base, yt))
    return dict(task=task, seed=seed, model=name, protocol=stamp, cpu=cpu,
                data_hash=digest(x, y, test, yt), split_hash=digest(train, val), n_inner=len(train),
                original=orig, raw_hash=digest(scores), **bench.previous.metrics(scores, yt), **info)


def validate(row, key, local, ref, stamp):
    if ((row["task"], row["seed"], row["model"]) != key or row["protocol"] != stamp
            or row["n_inner"] != local["n_inner"] or row["pairs"] != local["pairs"]
            or not row["pairs"] or not 0 <= row["cpu"] < np.inf
            or any(row[k] != ref[k] for k in ("data_hash", "split_hash"))
            or any(row["original"][k] != ref[k] for k in ("raw_hash", "pred_hash", *METRICS))):
        raise ValueError(f"{key} original fit or split mismatch")
    if (not all(bench.previous._hash_ok(row[k]) for k in ("raw_hash", "pred_hash", "inner_hash"))
            or not 0 <= row["logloss"] < np.inf or not 0 <= row["auc"] <= 1
            or not 0 <= row["brier"] <= 1
            or (not row["active"] and any(row[k] != v for k, v in row["original"].items()))):
        raise ValueError(f"{key} invalid corrected prediction")
    s = row["selected"]
    if (len(s["pair"]) != 2 or len(set(s["pair"])) != 2
            or not all(type(j) is int and 0 <= j < ref["features"] for j in s["pair"])
            or not 0 <= s["multiplier"] <= 1 or s["k"] not in SIZES
            or not all(0 <= s[k] < np.inf for k in ("before", "after", "bound"))
            or s["threshold"] != np.log(2*row["pairs"]*len(SIZES))
            or (s["bound"] > s["threshold"]) != row["active"]
            or s["before"]-s["after"] < s["bound"]-1e-7):
        raise ValueError(f"{key} invalid selection")


def jobs(records):
    return [(*split, name) for split, r in records.items() if r["pairs"] for name in parent.LIBS]


def audit(rows, records, ref, stamp):
    expected = set(jobs(records))
    for row in rows:
        key = row["task"], row["seed"], row["model"]
        if key not in expected:
            raise ValueError("Duplicate or unexpected record")
        expected.remove(key)
        validate(row, key, records[key[:2]], ref[key], stamp)
    if expected:
        raise ValueError("Missing paired controls")


def tables(rows, records, ref, stamp):
    audit(rows, records, ref, stamp)
    corrected = {(r["task"], r["seed"], r["model"]): r for r in rows}
    output = []
    for (task, seed), local in records.items():
        for name in METHODS:
            base = local["base"] if name == "local" else name
            old = ref[task, seed, base]
            new = local if name == "local" else corrected.get((task, seed, name))
            if new is None and local["pairs"]:
                raise ValueError("Unexpected fall-back to archived model")
            active = bool(new and new["active"])
            data = dict(task=task, seed=seed, series=local["series"], model=name, base=base,
                        pairs=local["pairs"], active=active, geo=task in GEO,
                        cpu=new["cpu"] if new else None)
            if new and new["selected"]:
                data.update(new["selected"])
            for m in METRICS:
                data["old_"+m] = old[m]
                data[m] = (new or old)[m]
            data.update(change=data["logloss"]-data["old_logloss"],
                        delta_old=local["logloss"]-data["old_logloss"],
                        delta=local["logloss"]-data["logloss"])
            output.append(data)
    fits = pd.DataFrame(output)
    group = fits.groupby(["series", "task", "model", "geo"])
    names = [*METRICS, *("old_"+k for k in METRICS), "change", "delta_old", "delta"]
    tasks = group[names].mean().assign(splits=group.size(), eligible=group.pairs.max() > 0,
                                       active=group.active.sum()).reset_index()
    subsets = {"100": tasks.series == 100, "102": tasks.series == 102,
               "all": np.ones(len(tasks), dtype=bool), "eligible": tasks.eligible, "geo": tasks.geo}
    means = []
    for label, mask in subsets.items():
        for model in METHODS:
            f = tasks[mask & (tasks.model == model)]
            summary = dict(panel=label, model=model, tasks=len(f), splits=f.splits.sum(),
                           active=f.active.sum(), **f[names].mean().to_dict())
            for k, prefix in (("change", "change_"), ("delta_old", "old_"), ("delta", "")):
                summary[prefix+"wins"] = (f[k] < -1e-12).sum()
                summary[prefix+"losses"] = (f[k] > 1e-12).sum()
                summary[prefix+"ties"] = (f[k].abs() <= 1e-12).sum()
            means.append(summary)
    return dict(fits=fits, tasks=tasks, means=pd.DataFrame(means))


def csv(table):
    return table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()


def report(rows, records, ref, stamp, build):
    result = tables(rows, records, ref, stamp)
    for k, table in result.items():
        path = OUT / (k+".csv")
        if build:
            path.write_bytes(csv(table))
        elif csv(table) != path.read_bytes():
            raise ValueError("Changed table")
    print(result["means"].round(6).to_string(index=False))


def prepare(task, seed, ref):
    source = parent.large.panel if seed == parent.large.SEED else parent.panel
    x, y, test, yt = source.load_split(task, seed)
    tr, val = bench.previous.split(x, y, seed)
    if digest(x, y, test, yt) != ref["data_hash"] or digest(tr, val) != ref["split_hash"]:
        raise ValueError("Changed archived input or split")
    return x, y, test, yt, tr, val


def cache(key):
    return OUT / (sha256(encode(key)).hexdigest()+".part")


def execute(records, ref, stamp, workers, saved=None):
    prior = {(r["task"], r["seed"], r["model"]): r for r in saved or []}
    pending, results = {}, {}

    def finish():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            key = pending.pop(future)
            row = future.result()
            validate(row, key, records[key[:2]], ref[key], stamp)
            if saved is not None:
                if dict(row, cpu=None) != dict(prior[key], cpu=None):
                    raise ValueError(f"Replay mismatch for {key}")
            else:
                file = cache(key)
                tmp = file.with_suffix(".tmp")
                tmp.write_bytes(encode(row))
                tmp.replace(file)
            results[key] = row
            print(len(results), "/", len(jobs(records)), *key, flush=True)

    with ProcessPoolExecutor(workers) as pool:
        for split, local in sorted(records.items(), key=lambda item: -item[1]["n_inner"]):
            if not local["pairs"]:
                continue
            inputs = None
            for name in parent.LIBS:
                key = (*split, name)
                if saved is None and cache(key).exists():
                    row = json.loads(cache(key).read_bytes())
                    validate(row, key, local, ref[key], stamp)
                    results[key] = row
                    continue
                while len(pending) >= workers + 2:
                    finish()
                if inputs is None:
                    inputs = prepare(*split, ref[key])
                future = pool.submit(measure, key, inputs, ref[key]["rounds"], ref[key]["weights"], stamp)
                pending[future] = key
        while pending:
            finish()
    return [results[key] for key in jobs(records)]


def checksums():
    return {f: sha256((OUT / f).read_bytes()).hexdigest() for f in FILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze", "build", "replay"):
        mode.add_argument("--"+arg, action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    records, ref, stamp = locked(args.build or args.replay)
    path = OUT / "runs.jsonl"
    manifest = OUT / "checksums.json"
    if args.build:
        if manifest.exists():
            raise FileExistsError("Use --replay to verify a completed run")
        saved = None
    else:
        if json.loads(manifest.read_bytes()) != checksums():
            raise ValueError("Changed results")
        saved = list(map(json.loads, path.read_bytes().splitlines()))
        report(saved, records, ref, stamp, False)
        if not args.replay:
            return
    actual = execute(records, ref, stamp, args.workers, saved)
    if locked(True)[2] != stamp:
        raise ValueError("Protocol changed while fitting")
    if args.build:
        report(actual, records, ref, stamp, True)
        path.write_bytes(b"".join(map(encode, actual)))
        manifest.write_bytes(encode(checksums()))
        for key in jobs(records):
            cache(key).unlink()
    else:
        print(f"Exactly reproduced {len(actual)} controls, excluding timings.")


if __name__ == "__main__":
    main()
