"""090. Expand five matched two-path estimators on the archived 088 partitions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.holdout088 import bench, panel
from research.search083 import run as wider
from boostpaths.compact import CompactBoost
from boostpaths.pathcontrast import path_weights
import numpy as np
import pandas as pd


ROOT = Path("results/090")
MODELS = ("compact", *wider.MODELS)
TABLES = ("tasks", "means", "effects")
ARTIFACTS = ("protocol.json", "runs.jsonl.gz", *(f"{name}.csv" for name in TABLES))


def compact_paths(seed):
    base = CompactBoost(random_state=seed)
    paths = [base._path(i, 768) for i in (0, 1, 0, 1, 1, 0)]
    for path, (_, spec) in zip(paths[2:], wider.configs("pulse", 0, seed)[2:], strict=True):
        path.set_params(**{k: spec[k] for k in ("depth", "l2", "learning_rate", "penalty") if k in spec})
    return paths


def candidate(name, x, y, train, val, seed):
    if name != "compact":
        return wider.candidate(name, x, y, train, val, seed)
    a, b = x[train], y[train]
    valid = x[val], y[val]
    curves = [path.fit(a, b, eval_set=valid, patience=50).validation_loss_
              for path in compact_paths(seed)]
    prior_rounds, prior_weights = path_weights(curves[:2], len(val))
    rounds, weights = path_weights(curves, len(val))
    np.testing.assert_array_equal(prior_rounds, rounds[:2])
    models = [path.set_params(n_estimators=int(n)).fit(x, y)
              for path, n in zip(compact_paths(seed), rounds, strict=True)]

    def predict(test):
        raw = [m.decision_function(test) for m in models]
        return (sum(w*f for w, f in zip(prior_weights, raw[:2], strict=True)),
                sum(w*f for w, f in zip(weights, raw, strict=True)))

    return predict, dict(rounds=rounds.tolist(), weights=weights.tolist(),
                         prior_weights=prior_weights.tolist(), evaluated=list(map(len, curves)))


def signature(training):
    tasks, prior = bench.locked(training)
    files = ("research/search090/run.py", "research/search090/plan.md", "research/search083/run.py")
    archive = bench.ROOT / "runs.jsonl.gz"
    checksum = sha256(archive.read_bytes()).hexdigest()
    checks = json.loads((bench.ROOT / "checksums.json").read_bytes())
    if checks[archive.name] != checksum or checks["protocol.json"] != prior:
        raise ValueError("088 protocol or training archive changed")
    return dict(models=list(MODELS), tasks=tasks, seeds=list(bench.SEEDS), prior=prior,
                archive=checksum, sources={name: bench._source_hash(Path(name)) for name in files},
                compact=[p.get_params() for p in compact_paths(0)])


def previous(protocol):
    with gzip.open(bench.ROOT / "runs.jsonl.gz", "rt", encoding="utf-8") as src:
        rows = [json.loads(line) for line in src]
    jobs = [(t, s) for t in protocol["tasks"] for s in protocol["seeds"]]
    bench.audit(rows, jobs, protocol["prior"])
    return {(r["task"], r["seed"], r["model"]): dict(data_hash=r["data_hash"],
            attempt=r["attempts"][0], first=r["first"]) for r in rows if r["model"] in MODELS}


def validate(row, prior, stamp):
    first = prior["attempt"]
    if (row["stamp"] != stamp or row["data_hash"] != prior["data_hash"]
            or row["split_hash"] != first["split_hash"] or row["first"] != prior["first"]
            or row["prior_raw_hash"] != first["raw_hash"] or row["rounds"][:2] != first["rounds"]
            or row["prior_weights"] != first["weights"] or row["prior_cpu"] != first["cpu"]):
        raise ValueError("Failed to reproduce the first two paths of 088")
    if (not all(len(row[k]) == 6 for k in ("rounds", "evaluated", "weights"))
            or not all(1 <= n <= t <= 768 for n, t in zip(row["rounds"], row["evaluated"]))
            or not np.isclose(sum(row["weights"]), 1., atol=1e-10, rtol=0)
            or min(row["weights"]) < 0 or not bench._hash_ok(row["raw_hash"])
            or not bench._hash_ok(row["pred_hash"]) or not 0 <= row["logloss"] < np.inf
            or not 0 <= row["cpu"] < np.inf or not 0 <= row["auc"] <= 1
            or not 0 <= row["brier"] <= 1):
        raise ValueError("Invalid six-path calculation")


def cache(job):
    return ROOT / (sha256(bench._json(job)).hexdigest() + ".part")


def measure(job, prior, stamp, replay):
    task, seed, name = job
    path = cache(job)
    if not replay and path.exists():
        row = json.loads(path.read_bytes())
        validate(row, prior, stamp)
        return row
    x, y, test, yt = panel.load_split(task, seed)
    start = time.process_time()
    train, val = bench.previous.split(x, y, seed)
    predict, details = candidate(name, x, y, train, val, seed)
    cpu = time.process_time() - start
    base, full = predict(test)
    row = dict(task=task, seed=seed, model=name, stamp=stamp, cpu=cpu,
               prior_cpu=prior["attempt"]["cpu"], data_hash=bench.run.digest(x, y, test, yt),
               split_hash=bench.run.digest(train, val), prior_raw_hash=bench.run.digest(base),
               raw_hash=bench.run.digest(full), first=bench.metrics(base, yt),
               **details, **bench.metrics(full, yt))
    validate(row, prior, stamp)
    if not replay:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(bench._json(row))
        tmp.replace(path)
    return row


def audit(rows, prior, stamp):
    expected = set(prior)
    for row in rows:
        key = (row["task"], row["seed"], row["model"])
        if key not in expected:
            raise ValueError("Duplicate or unknown run")
        expected.remove(key)
        validate(row, prior[key], stamp)
    if expected:
        raise ValueError("Missing runs")


def summarize(rows):
    table = pd.DataFrame([
        dict(task=r["task"], model=r["model"], two=r["first"]["logloss"], six=r["logloss"],
             auc2=r["first"]["auc"], auc6=r["auc"], brier2=r["first"]["brier"], brier6=r["brier"],
             cpu2=r["prior_cpu"], cpu6=r["cpu"], extra_weight=sum(r["weights"][2:]))
        for r in rows])
    tasks = table.groupby(["task", "model"], as_index=False).mean()
    tasks["rank2"] = tasks.groupby("task").two.rank()
    tasks["rank6"] = tasks.groupby("task").six.rank()
    means = tasks.drop(columns="task").groupby("model", as_index=False).mean()
    two = tasks.pivot(index="task", columns="model", values="two")
    six = tasks.pivot(index="task", columns="model", values="six")
    effects = []
    for name in MODELS:
        effects.append(dict(scheme="expanded", model=name, reference=name,
                            **bench.previous.paired(six[name], two[name], .99)))
    for scheme, a, b in (("6v6", six, six), ("2v6", two, six), ("2v2", two, two)):
        for name in MODELS[1:]:
            level = 1 - .05/(3 if name in bench.run.BASELINES else 1)
            effects.append(dict(scheme=scheme, model="compact", reference=name,
                                **bench.previous.paired(a["compact"], b[name], level)))
    return dict(tasks=tasks, means=means, effects=pd.DataFrame(effects))


def report(rows, prior, stamp, build):
    audit(rows, prior, stamp)
    tables = summarize(rows)
    for name, table in tables.items():
        blob = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        path = ROOT / (name + ".csv")
        if build:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError(f"Different table {name}")
    print(tables["means"].round(6).to_string(index=False))
    print(tables["effects"].round(6).to_string(index=False))


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in ARTIFACTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze", "build", "replay"):
        mode.add_argument("--"+arg, action="store_true")
    parser.add_argument("--workers", type=int, default=10, choices=range(1, 11))
    args = parser.parse_args()
    protocol = ROOT / "protocol.json"
    archive = ROOT / "runs.jsonl.gz"
    manifest = ROOT / "checksums.json"
    settings = signature(args.freeze or args.build or args.replay)
    blob = bench._json(settings)
    if args.freeze:
        ROOT.mkdir(parents=True, exist_ok=True)
        if archive.exists() or manifest.exists() or any(ROOT.glob("*.part")):
            raise FileExistsError("Keep the existing results")
        with protocol.open("xb") as f:
            f.write(blob)
        return
    if blob != protocol.read_bytes():
        raise ValueError("Protocol changed")
    stamp = sha256(blob).hexdigest()
    prior = previous(settings)
    if args.build:
        if manifest.exists():
            raise FileExistsError("Use --replay to verify a finished run")
    else:
        if json.loads(manifest.read_bytes()) != checksums():
            raise ValueError("Result checksum failure")
        with gzip.open(archive, "rt", encoding="utf-8") as src:
            saved = [json.loads(line) for line in src]
        report(saved, prior, stamp, False)
        if not args.replay:
            return

    jobs = sorted(prior, key=lambda j: -prior[j]["attempt"]["cpu"])
    bench.warm()
    with ProcessPoolExecutor(args.workers, initializer=bench.warm) as pool:
        futures = [pool.submit(measure, j, prior[j], stamp, args.replay) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            f.result()
            if i % 20 == 0 or i == len(futures):
                print(i, len(futures), flush=True)
        rows = [f.result() for f in futures]
    if signature(True) != settings or blob != protocol.read_bytes():
        raise ValueError("Protocol changed during the run")
    if args.build:
        report(rows, prior, stamp, True)
        archive.write_bytes(gzip.compress(b"".join(map(bench._json, rows)), mtime=0))
        manifest.write_bytes(bench._json(checksums()))
        for j in jobs:
            cache(j).unlink()
    else:
        for a, b in zip(rows, saved, strict=True):
            if {**a, "cpu": None} != {**b, "cpu": None}:
                raise ValueError("Replay mismatch")
        print(f"Reproduced {len(rows)} six-path fits and their two-path references")


if __name__ == "__main__":
    main()
