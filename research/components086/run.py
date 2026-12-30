"""Paired component study on known tasks, separate from the new panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.search083.run import earlier, bench, panel, paired, previous
from research.compact085.pilot import warm
from boostpaths.compact import CompactBoost
import numpy as np
import pandas as pd

OUT = Path("results/086")
CACHE = Path("outputs/components086")
VARIANTS = {
    "compact": {}, "no_refine": {"refine": False}, "no_refit": {"extra": 0.},
    "constant": {"penalty": .9, "drift": 0.}, "tree_control": {"hybrid": False},
    "no_product": {"max_order": 1}, "no_projection": {"projection": False},
}
LIBS = {"catboost", "lightgbm", "xgboost"}
PRIOR = LIBS | {"pulse", "trees"}


def signature():
    files = [Path(__file__), Path(__file__).with_name("plan.md"), Path("research/search083/run.py"),
             Path("results/088/protocol.json")]
    files += [Path(f"results/{tag}/{name}") for tag in ("077", "078")
              for name in ("tasks.csv", "runs.jsonl.gz")]
    files += [Path("results/072/runs.jsonl.gz"), Path("src/boostpaths/compact.py"),
              Path("src/boostpaths/compact_kernel.py")]
    return {f.name if f.is_absolute() else f.as_posix(): (
        sha256(f.read_bytes()).hexdigest() if f.suffix == ".gz" else bench._source_hash(f))
        for f in files}


@lru_cache(maxsize=3)
def load(tag, task, seed, expected_hash):
    loader = panel if tag == "078" else earlier.panel
    x, y, test, yt = loader.load_split(task, seed)
    train, val = bench.split(x, y, seed) if tag == "078" else bench.run.inner_split(x, seed)
    parts = [x, y, test, yt] + ([] if tag == "078" else [train, val])
    if bench.run.digest(*parts) != expected_hash:
        raise ValueError(f"Data mismatch {tag} {task} {seed}")
    return x, y, test, yt, val


def fit(job, digest, stamp, replay):
    tag, task, seed, name = job
    file = CACHE / f"{tag}-{task}-{seed}-{name}.json"
    if file.exists() and not replay:
        row = json.loads(file.read_bytes())
        if row["stamp"] != stamp:
            raise ValueError(f"Stale {file}")
        return row
    x, y, test, yt, val = load(tag, task, seed, digest)
    start = time.process_time()
    m = CompactBoost(random_state=seed, **VARIANTS[name]).fit(x, y, validation_indices=val)
    cpu = time.process_time()-start
    steps = m.estimators_[1].steps_
    row = dict(panel=tag, task=task, seed=seed, model=name, cpu=cpu, stamp=stamp,
               data_hash=digest, validation=bench.run.digest(val), n_train=len(x),
               features=x.shape[1], length=len(steps), weight=m.weights_[1],
               probes=sum(s.searched for s in steps),
               accepted=sum(s.challenger is not None for s in steps),
               **bench.metrics(m.decision_function(test), yt))
    if not replay:
        tmp = file.with_suffix(".tmp")
        tmp.write_bytes(bench._json(row))
        tmp.replace(file)
    return row


def prior_table(prior):
    frames = []
    for tag in ("077", "078"):
        data = pd.read_csv(f"results/{tag}/tasks.csv")
        stage = "first" if tag == "078" else "transfer"
        subset = data.loc[(data.stage == stage) & data.model.isin(PRIOR)].copy()
        subset["panel"] = tag
        frames.append(subset)
    table = pd.concat(frames, ignore_index=True)
    if len(table) != 78*5 or not (table.splits == 3).all():
        raise ValueError("Incomplete controls")
    lookup = table.set_index(["panel", "task", "model"])
    for tag, task, name in lookup.index:
        if name == "trees":
            continue
        scores = [v[1] for (t, d, _, m), v in prior.items() if (t, d, m) == (tag, task, name)]
        if len(scores) != 3 or abs(lookup.at[(tag, task, name), "logloss"]-np.mean(scores)) > 1e-10:
            raise ValueError(f"Wrong archived score {tag} {task} {name}")
    return table


def summarize(tasks):
    result = []
    for tag, sub in [("077", tasks[tasks.panel == "077"]), ("078", tasks[tasks.panel == "078"]),
                     ("both", tasks), ("p<=25", tasks[tasks.features <= 25]),
                     ("p>25", tasks[tasks.features > 25])]:
        matrix = sub.pivot(index=["panel", "task"], columns="model", values="logloss")
        if matrix.isna().any().any() or set(matrix.columns) != set(VARIANTS) | PRIOR:
            raise ValueError("Unpaired scores")
        for model, frame in sub.groupby("model"):
            k = 3 if model in LIBS else 8
            effect = {} if model == "compact" else dict(
                level=1-.05/k, **paired(matrix.compact-matrix[model], k))
            result.append(dict(group=tag, model=model, tasks=len(matrix),
                               **frame[["logloss", "brier", "auc", "cpu", "probes", "accepted",
                                        "length", "weight"]].mean().to_dict(), **effect))
    return pd.DataFrame(result)


def report(rows, jobs, stamp, prior, build):
    if len(rows) != len(jobs):
        raise ValueError("Incomplete runs")
    for row, job in zip(rows, jobs, strict=True):
        tag, task, seed, name = job
        if (tuple(row[k] for k in ("panel", "task", "seed", "model")) != job or
                row["stamp"] != stamp or row["data_hash"] != prior[tag, task, seed, "pulse"][2]
                or not (0 <= row["accepted"] <= row["probes"] <= row["length"] <= 768)
                or not 0 <= row["weight"] <= 1 or len(row["pred_hash"]) != 64):
            raise ValueError(f"Bad row {job}")
    data = pd.DataFrame(rows)
    if data.groupby(["panel", "task", "seed"]).validation.nunique().max() != 1:
        raise ValueError("Validation mismatch")
    keys = ["panel", "task", "model"]
    fields = ["n_train", "features", "logloss", "brier", "auc", "cpu"]
    controls = prior_table(prior)[keys+fields]
    tasks = data.groupby(keys, as_index=False)[fields+["length", "weight", "probes", "accepted"]].mean()
    tasks = pd.concat([tasks, controls], ignore_index=True).sort_values(keys)
    effects = summarize(tasks)
    for name, frame in (("effects", effects), ("tasks", tasks)):
        blob = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        target = OUT / (name+".csv")
        if build:
            target.write_bytes(blob)
        elif blob != target.read_bytes():
            raise ValueError(f"Different table {name}")
    print(effects[effects.group == "both"].round(6).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze", "build", "replay"):
        mode.add_argument("--"+arg, action="store_true")
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    protocol = OUT / "protocol.json"
    archive = OUT / "runs.jsonl.gz"
    if args.freeze:
        with protocol.open("xb") as f:
            f.write(bench._json(signature()))
        return
    frozen = json.loads(protocol.read_bytes())
    # Pin the original file list after the later compact_six module appeared.
    # Leave all original run identifiers and other registered hashes unchanged.
    change = OUT / "source-fix.json"
    if change.exists():
        fix = json.loads(change.read_bytes())
        if frozen["run.py"] == fix["before"]:
            frozen["run.py"] = fix["after"]
    if frozen != signature():
        raise ValueError("Protocol changed")
    stamp = sha256(protocol.read_bytes()).hexdigest()
    prior = previous()
    jobs = [(*j[:3], m) for j in sorted(prior, key=lambda j: -prior[j][-1])
            if j[-1] == "pulse" for m in VARIANTS]
    if not args.build:
        with gzip.open(archive, "rt") as file:
            saved = list(map(json.loads, file))
        report(saved, jobs, stamp, prior, False)
        if not args.replay:
            return
    warm()
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=warm) as pool:
        futures = [pool.submit(fit, j, prior[(*j[:3], "pulse")][2], stamp, args.replay) for j in jobs]
        for i, done in enumerate(as_completed(futures)):
            done.result()
            if (i+1) % 40 == 0:
                print(i+1, len(futures), flush=True)
        rows = [f.result() for f in futures]
    if args.replay:
        for i, (r, s) in enumerate(zip(rows, saved, strict=True)):
            if dict(r, cpu=None) != dict(s, cpu=None):
                raise ValueError(f"Replay mismatch at {jobs[i]}")
        print(f"Verified {len(rows)} fits")
    else:
        report(rows, jobs, stamp, prior, True)
        archive.write_bytes(gzip.compress(b"".join(bench._json(r) for r in rows), mtime=0))


if __name__ == "__main__":
    main()
