"""142. Triple-refit library controls on the two remaining external splits of 131."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import time

from research.repeat140 import run as controls
import numpy as np
import pandas as pd


ROOT = Path("results/142")
OUTERS = (131012, 131013)
bench, match, source = controls.bench, controls.match, controls.source
digest, encode, seeds = controls.digest, controls.encode, controls.seeds
METRICS, LIBS = controls.METRICS, controls.LIBS
SHARED = ("n_train", "n_test", "features", "groups", "n", "eligible", "data_hash",
          "groups_hash", "design_hash", "rows_hash")


def slots(outer):
    return (outer, outer+3)


def dataset(task, outer, config):
    meta, data, _ = bench.prepare(task, outer, task in config["categorical_tasks"])
    if meta != config["splits"][task][str(outer)]:
        raise ValueError(f"{task} does not match 131/{outer}")
    x, y, test, yt, tr, val, groups, _ = data
    splits = {j: bench.previous.split(x, y, j) for s in slots(outer) for j in seeds(s)}
    if digest(tr, val) != digest(*splits[outer]):
        raise ValueError("Initial internal split changed")
    profile = match.profile(x, y, test, match.design(task, x, test, groups))
    if not profile["eligible"] or profile["groups"] != meta["groups"]:
        raise ValueError("Unpaired design")
    registry = {k: (meta | profile)[k] for k in SHARED}
    registry["splits"] = controls.hashes(splits)
    return registry, (x, y, test, yt, groups, splits)


def signature():
    config, prior = bench.locked(True)
    if bench.checksums() != json.loads((bench.ROOT/"checksums.json").read_bytes()) or len(config["tasks"]) != 20:
        raise ValueError("Changed benchmark")
    bench.audit(controls.old.read(bench.ROOT/"runs.jsonl.gz"), config, prior)
    registry = {str(s): {t: dataset(t, s, config)[0] for t in config["tasks"]} for s in OUTERS}
    files = ("research/repeat142/run.py", "research/repeat142/plan.md", "research/repeat140/run.py",
             "research/joint115/run.py", "research/matched124/run.py", "research/audit132/run.py",
             "research/external101/run.py", "research/explain079/attribution.py",
             "research/compact087/run.py", "results/131/checksums.json")
    return dict(models=list(LIBS), outer=list(OUTERS), prior=prior, registry=registry,
                files={p: source.hash_file(p) for p in files})


@lru_cache(maxsize=1)
def settings():
    config, prior = bench.locked(True)
    sign = json.loads((ROOT/"protocol.json").read_bytes())
    if prior != sign["prior"]:
        raise ValueError("Unexpected 131 protocol")
    first = {(r["task"], r["seed"], r["model"]): r
             for r in controls.old.read(bench.ROOT/"runs.jsonl.gz")
             if r["model"] in LIBS and r["seed"] in OUTERS}
    return config, sign["registry"], first


def jobs():
    registry = settings()[1]
    designs = [(t, s) for s in OUTERS for t in registry[str(s)]]
    designs.sort(key=lambda k: (-registry[str(k[1])][k[0]]["n_train"]
                                *registry[str(k[1])][k[0]]["features"], *k))
    return [(task, outer, seed, name) for task, outer in designs for seed in slots(outer) for name in LIBS]


def measure(key, data, meta):
    task, outer, seed, name = key
    x, y, test, yt, groups, splits = data
    start = time.process_time()
    fitted = [bench.fit(name, x, y, *splits[j], j) for j in seeds(seed)]
    cpu = time.process_time()-start
    model = controls.Average([m for m, _ in fitted])
    components, logits = [], []
    for j, (component, details) in zip(seeds(seed), fitted, strict=True):
        f = match.a._predict(component.decision_function, test)
        logits.append(f)
        components.append(dict(seed=j, split_hash=digest(*splits[j]), raw_hash=digest(f),
                               **details, **bench.previous.metrics(f, yt)))
    raw = match.a._predict(model.decision_function, test)
    np.testing.assert_array_equal(raw, np.mean(logits, axis=0, dtype=np.float64))
    slot = match.SEEDS[slots(outer).index(seed)]
    e = match.collect(task, slot, name, model, x, y, test, groups)
    if (e["seed"] != slot or e["method"] != name or digest(x, y, test, yt) != meta["data_hash"]
            or digest(groups) != meta["groups_hash"]):
        raise ValueError("Unexpected explanation identity or changed inputs")
    explanation = dict(e, seed=seed)
    return dict(task=task, outer=outer, seed=seed, model=name, components=components, cpu=cpu,
                **{k: meta[k] for k in SHARED}, split_hash=digest(*splits[seed]), raw_hash=digest(raw),
                explain=explanation, explain_hash=sha256(encode(explanation)).hexdigest(),
                **bench.previous.metrics(raw, yt))


def validate(row, meta, ref):
    name, outer, s = row["model"], row["outer"], row["seed"]
    parts = row["components"]
    if (name not in LIBS or outer not in OUTERS or s not in slots(outer) or len(parts) != 3
            or not 0 <= row["cpu"] < np.inf or not controls.old.valid_score(row)
            or any(row[k] != meta[k] for k in SHARED)
            or row["split_hash"] != meta["splits"][str(s)]
            or sha256(encode(row["explain"])).hexdigest() != row["explain_hash"]):
        raise ValueError("Invalid inputs, score or explanation digest")
    if (ref["task"] != row["task"] or ref["seed"] != outer or ref["model"] != name
            or any(ref[k] != row[k] for k in ("data_hash", "groups_hash", "features", "rows_hash"))
            or (s == outer and any(parts[0][k] != ref[k] for k in (*controls.old.CHECK, *METRICS)))):
        raise ValueError("Mismatch with archived component of 131")
    for j, p in zip(seeds(s), parts, strict=True):
        if (p["seed"] != j or p["split_hash"] != meta["splits"][str(j)] or not controls.old.valid_score(p)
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
    labels = dict(zip(slots(outer), match.SEEDS, strict=True))
    info = dict(row, seed=labels[s], explain=dict(e, seed=labels[s]),
                **{k: parts[0][k] for k in ("rounds", "weights", "evaluated")})
    match.validate(info, dict(meta, splits={str(label): meta["splits"][str(j)] for j, label in labels.items()}))


def fit(key):
    config, registry, first = settings()
    task, outer, _, name = key
    meta, data = dataset(task, outer, config)
    if meta != registry[str(outer)][task]:
        raise ValueError("Different design or training splits")
    row = measure(key, data, meta)
    validate(row, meta, first[task, outer, name])
    return row


def tables(rows):
    _, registry, first = settings()
    index = {}
    if [(r["task"], r["outer"], r["seed"], r["model"]) for r in rows] != jobs():
        raise ValueError("Missing or unordered measurements")
    for row in rows:
        task, outer, seed, name = key = row["task"], row["outer"], row["seed"], row["model"]
        validate(row, registry[str(outer)][task], first[task, outer, name])
        index[key] = row
    tasks = []
    for outer in OUTERS:
        for task in sorted(registry[str(outer)]):
            for name in LIBS:
                pair = [index[task, outer, s, name] for s in slots(outer)]
                line = dict(outer=outer, **match.pair(*pair))
                for field in (*METRICS, "cpu"):
                    line[field] = np.mean([r[field] for r in pair])
                tasks.append(line)
    frame = pd.DataFrame(tasks)
    frame["rank"] = frame.groupby(["outer", "task"]).logloss.rank()
    metrics = [*METRICS, "cpu", "rank", *match.HARM]
    if not np.isfinite(frame[metrics]).all().all():
        raise ValueError("Nonfinite explanation or prediction scores")
    means = frame.groupby(["outer", "model"], as_index=False)[metrics].mean()
    return dict(tasks=frame, means=means)


if __name__ == "__main__":
    source.run(ROOT, signature, jobs, fit, tables)
