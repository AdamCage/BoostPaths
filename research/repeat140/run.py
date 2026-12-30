"""140. Three-library, three-refit controls on the explanation design of 132."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import time

from research.audit132 import run as audit
from research.joint115 import run as source
from research.matched124 import run as old
import numpy as np
import pandas as pd


ROOT = Path("results/140")
bench, match = audit.bench, audit.match
digest, encode = bench.digest, bench.encode
SEEDS, LIBS = audit.SEEDS, match.LIBS
METRICS = ("logloss", "brier", "auc")


def seeds(s):
    return (s, s+1000, s+2000)


def dataset(task, config):
    frozen = config["splits"][task][str(SEEDS[0])]
    observed, data, _ = bench.prepare(task, SEEDS[0], task in config["categorical_tasks"])
    if observed != frozen:
        raise ValueError(f"{task} does not match 131")
    x, y, test, yt, tr, val, groups, _ = data
    splits = {j: bench.previous.split(x, y, j) for s in SEEDS for j in seeds(s)}
    if digest(tr, val) != digest(*splits[SEEDS[0]]):
        raise ValueError("Initial split changed")
    return x, y, test, yt, groups, splits


def hashes(splits):
    return {str(j): digest(*pair) for j, pair in splits.items()}


def signature():
    config, registry, stamp, prior = audit.locked(True)
    if (audit.checksums() != json.loads((audit.ROOT/"checksums.json").read_bytes())
            or len(registry) != 20 or not all(m["eligible"] for m in registry.values())):
        raise ValueError("Changed panel or explanation archive")
    audit.tables(old.read(audit.ROOT/"runs.jsonl.gz"), registry, stamp, audit.first_rows(config, prior))
    splits = {}
    for task, meta in registry.items():
        splits[task] = hashes(dataset(task, config)[-1])
        if any(splits[task][s] != value for s, value in meta["splits"].items()):
            raise ValueError("Different inner design")
    files = ("research/repeat140/run.py", "research/repeat140/plan.md", "research/joint115/run.py",
             "research/matched124/run.py", "results/132/checksums.json", "results/131/checksums.json")
    return dict(models=list(LIBS), seeds=list(SEEDS), prior=stamp, splits=splits,
                files={p: source.hash_file(p) for p in files})


@lru_cache(maxsize=1)
def settings():
    cfg, registry, stamp, _ = audit.locked(True)
    sign = json.loads((ROOT/"protocol.json").read_bytes())
    if stamp != sign["prior"]:
        raise ValueError("Unexpected audit protocol")
    first = {(r["task"], r["seed"], r["model"]): r
             for r in old.read(audit.ROOT/"runs.jsonl.gz") if r["model"] in LIBS}
    return cfg, registry, sign["splits"], first


def jobs():
    registry = settings()[1]
    tasks = sorted(registry, key=lambda t: (-registry[t]["n_train"]*registry[t]["features"], t))
    return [(task, s, name) for task in tasks for s in SEEDS for name in LIBS]


class Average(old.Average):
    def __init__(self, models):
        if len(models) != 3:
            raise ValueError("Three components required")
        self.models = models


def measure(key, data):
    task, seed, name = key
    x, y, test, yt, groups, splits = data
    start = time.process_time()
    fitted = [bench.fit(name, x, y, *splits[j], j) for j in seeds(seed)]
    cpu = time.process_time()-start
    model = Average([m for m, _ in fitted])
    components, logits = [], []
    for j, (component, details) in zip(seeds(seed), fitted, strict=True):
        f = match.a._predict(component.decision_function, test)
        logits.append(f)
        components.append(dict(seed=j, split_hash=digest(*splits[j]), raw_hash=digest(f),
                               **details, **bench.previous.metrics(f, yt)))
    raw = match.a._predict(model.decision_function, test)
    np.testing.assert_array_equal(raw, np.mean(logits, axis=0, dtype=np.float64))
    e = match.collect(task, audit.SLOTS[seed], name, model, x, y, test, groups)
    if e["seed"] != audit.SLOTS[seed] or e["method"] != name:
        raise ValueError("Unexpected explanation identity")
    explanation = dict(e, seed=seed)
    return dict(task=task, seed=seed, model=name, components=components, cpu=cpu,
                raw_hash=digest(raw), data_hash=digest(x, y, test, yt), groups_hash=digest(groups),
                explain=explanation, explain_hash=sha256(encode(explanation)).hexdigest(),
                **bench.previous.metrics(raw, yt))


def validate(row, meta, splits, first):
    name, s = row["model"], row["seed"]
    parts = row["components"]
    if (name not in LIBS or s not in SEEDS or len(parts) != 3
            or any(parts[0][k] != first[k] for k in old.CHECK)
            or not 0 <= row["cpu"] < np.inf or not old.valid_score(row)
            or any(row[k] != meta[k] for k in ("data_hash", "groups_hash"))
            or sha256(encode(row["explain"])).hexdigest() != row["explain_hash"]):
        raise ValueError("Invalid 132 component, inputs, score or explanation digest")
    for j, p in zip(seeds(s), parts, strict=True):
        if (p["seed"] != j or p["split_hash"] != splits[str(j)] or not old.valid_score(p)
                or not bench.previous._hash_ok(p["curves_hash"])
                or not bench.matched._probabilities(p["weights"], 6)
                or len(p["rounds"]) != 6 or len(p["evaluated"]) != 6
                or not all(type(a) is int and type(b) is int and 1 <= a <= b <= 768
                           for a, b in zip(p["rounds"], p["evaluated"]))):
            raise ValueError("Invalid six-path component")
    e = row["explain"]
    if (e["method"] != name or e["seed"] != s or not bench.previous._hash_ok(e["scores_hash"])
            or not bench.previous._hash_ok(e["mask_hash"])):
        raise ValueError("Invalid explanation identity")
    info = dict(row, **{k: meta[k] for k in ("features", "n_test", "n_train")},
                **{k: parts[0][k] for k in ("rounds", "weights", "evaluated", "split_hash")})
    match.validate(audit.legacy(info),
                   dict(meta, splits={str(audit.SLOTS[j]): splits[str(j)] for j in SEEDS}))


def fit(key):
    cfg, registry, splits, first = settings()
    task = key[0]
    data = dataset(task, cfg)
    if hashes(data[-1]) != splits[task]:
        raise ValueError("Different training splits")
    row = measure(key, data)
    validate(row, registry[task], splits[task], first[key])
    return row


def tables(rows):
    _, registry, splits, first = settings()
    index = {}
    if [(r["task"], r["seed"], r["model"]) for r in rows] != jobs():
        raise ValueError("Missing or unordered measurements")
    for row in rows:
        task, seed, name = key = row["task"], row["seed"], row["model"]
        validate(row, registry[task], splits[task], first[key])
        index[key] = row
    tasks = []
    for task, meta in sorted(registry.items()):
        for name in LIBS:
            pair = [dict(index[task, s, name], features=meta["features"], n_test=meta["n_test"])
                    for s in SEEDS]
            line = match.pair(*pair)
            for field in (*METRICS, "cpu"):
                line[field] = np.mean([r[field] for r in pair])
            tasks.append(line)
    frame = pd.DataFrame(tasks)
    frame["rank"] = frame.groupby("task").logloss.rank()
    metrics = [*METRICS, "cpu", "rank", *match.HARM]
    if not np.isfinite(frame[metrics]).all().all():
        raise ValueError("Nonfinite explanation or prediction scores")
    means = frame.groupby("model", as_index=False)[metrics].mean()
    return dict(tasks=frame, means=means)


if __name__ == "__main__":
    source.run(ROOT, signature, jobs, fit, tables)
