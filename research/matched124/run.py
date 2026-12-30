"""124. Equal component counts for the three library controls of experiment 123."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.average123 import run as source
import numpy as np
import pandas as pd
from scipy.stats import t


bench, audit, match = source.bench, source.audit, source.match
digest, encode = bench.digest, bench.encode
ROOT = Path("results/124")
LIBS = match.LIBS
SEEDS = audit.SEEDS
MODELS = ("averaged", *LIBS)
CHECK = ("raw_hash", "pred_hash", "curves_hash", "rounds", "weights", "evaluated", "split_hash")
TABLES = ("tasks", "means", "effects", "predictive")
FILES = ("protocol.json", "runs.jsonl.gz", *(name+".csv" for name in TABLES))


def seeds(seed):
    return source.SplitAveragedBoost(random_state=seed).seeds()


def read(path):
    return list(map(json.loads, gzip.decompress(path.read_bytes()).splitlines()))


def setup(training):
    config, registry, joint, previous = source.history(training)
    blob = source.PROTOCOL.read_bytes()
    sign = json.loads(blob)
    hashes = sign.pop("splits")
    if (sign != source.signature() or set(hashes) != set(registry) or len(registry) != 24
            or sum(v["eligible"] for v in registry.values()) != 21):
        raise ValueError("Changed panel or 123 protocol")
    first = {(r["task"], r["seed"], r["model"]): r
             for r in read(audit.ROOT / "runs.jsonl.gz") if r["model"] in LIBS}
    for task, meta in registry.items():
        if (set(hashes[task]) != {str(j) for s in SEEDS for j in seeds(s)}
                or any(hashes[task][str(s)] != meta["splits"][str(s)] for s in SEEDS)):
            raise ValueError("Different inner splits")
    files = [Path("research/matched124") / f for f in ("run.py", "plan.md")]
    signature = dict(prior=sha256(blob).hexdigest(), models=list(MODELS), seeds=list(SEEDS),
                     hashes={p.as_posix(): bench.previous._source_hash(p) for p in files})
    return signature, config, registry, hashes, first, joint, previous


def archived(registry, joint, previous):
    rows = read(source.ARCHIVE)
    tables = source.tables(rows, registry, joint, previous)
    for name, frame in tables.items():
        blob = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if (source.ROOT / (name+".csv")).read_bytes() != blob:
            raise ValueError("Changed table in 123")
    return rows


class Average:
    def __init__(self, models):
        if len(models) != 4:
            raise ValueError("Four components required")
        self.models = models

    def decision_function(self, x):
        return np.mean([model.decision_function(x) for model in self.models], axis=0, dtype=np.float64)


def measure(task, seed, name, data):
    x, y, test, yt, groups, splits = data
    members = seeds(seed)
    start = time.process_time()
    fitted = [bench.fit(name, x, y, *splits[j], j) for j in members]
    cpu = time.process_time()-start
    model = Average([m for m, _ in fitted])
    components, logits = [], []
    for j, (component, details) in zip(members, fitted, strict=True):
        f = match.a._predict(component.decision_function, test)
        logits.append(f)
        components.append(dict(seed=j, split_hash=digest(*splits[j]), raw_hash=digest(f),
                               **details, **bench.previous.metrics(f, yt)))
    raw = match.a._predict(model.decision_function, test)
    np.testing.assert_array_equal(raw, np.mean(logits, axis=0))
    e = match.collect(task, audit.SLOTS[seed], name, model, x, y, test, groups)
    if e["seed"] != audit.SLOTS[seed] or e["method"] != name:
        raise ValueError("Unexpected explanation identity")
    return dict(task=task, seed=seed, model=name, components=components, cpu=cpu,
                raw_hash=digest(raw), data_hash=digest(x, y, test, yt), groups_hash=digest(groups),
                explain=dict(e, seed=seed), **bench.previous.metrics(raw, yt))


def execute(config, registry, hashes, workers):
    jobs, records = {}, {}
    with ProcessPoolExecutor(workers) as pool:
        for task in sorted(registry, key=lambda k: -registry[k]["n_train"]*registry[k]["features"]):
            observed, data = source.dataset(task, config, registry[task])
            if observed != hashes[task]:
                raise ValueError(f"{task} differs from 123")
            for s in SEEDS:
                for name in LIBS:
                    jobs[pool.submit(measure, task, s, name, data)] = task, s, name
        for future in as_completed(jobs):
            key = jobs[future]
            row = future.result()
            if key != (row["task"], row["seed"], row["model"]):
                raise ValueError("Unpaired worker record")
            records[key] = row
            if len(records) % 6 == 0:
                print(len(records), "/", len(jobs), flush=True)
    return [records[k] for k in sorted(records)]


def valid_score(row):
    return (0 <= row["logloss"] < np.inf and 0 <= row["auc"] <= 1 and 0 <= row["brier"] <= 1
            and all(bench.previous._hash_ok(row[f]) for f in ("raw_hash", "pred_hash")))


def validate(row, meta, hashes, ref):
    seed, name = row["seed"], row["model"]
    parts, e = row["components"], row["explain"]
    if (len(parts) != 4 or any(parts[0][k] != ref[k] for k in CHECK)
            or not 0 <= row["cpu"] < np.inf or not valid_score(row)
            or any(row[k] != meta[k] for k in ("data_hash", "groups_hash"))):
        raise ValueError("Changed 119 component, inputs or score")
    for j, p in zip(seeds(seed), parts, strict=True):
        if (p["seed"] != j or p["split_hash"] != hashes[str(j)] or not valid_score(p)
                or not bench.previous._hash_ok(p["curves_hash"])
                or not bench.matched._probabilities(p["weights"], 6)
                or len(p["rounds"]) != 6 or len(p["evaluated"]) != 6
                or not all(1 <= n <= m <= 768 for n, m in zip(p["rounds"], p["evaluated"]))):
            raise ValueError("Invalid six-path component")
    if (e["method"] != name or e["seed"] != seed or e["raw_hash"] != row["raw_hash"]
            or any(e[k] != meta[k] for k in ("n", "groups", "eligible", "design_hash"))
            or not bench.previous._hash_ok(e["scores_hash"])
            or not 0 <= e["error"] <= 1e-8 or not 0 <= e["active"] <= e["n"]
            or not (e["n"]-e["active"])*e["groups"]+e["active"] <= e["size_sum"] <= e["n"]*e["groups"]):
        raise ValueError("Unpaired explanation")
    if e["eligible"]:
        match._top(e)
        if (not bench.previous._hash_ok(e["mask_hash"]) or not 0 <= e["mask_points"] <= e["n"]*128
                or not 0 <= e["half_hits"] <= e["n"]*3):
            raise ValueError("Invalid mask or permutation record")


def bounds(frame):
    panel = frame[frame.eligible]
    n = panel.task.nunique()
    if n < 2 or set(panel.model) != set(MODELS) or len(panel) != n*4:
        raise ValueError("Incomplete eligible panel")
    critical = t.ppf(1-.05/9, n-1)
    result = []
    for metric, sign in match.HARM.items():
        scores = panel.pivot(index="task", columns="model", values=metric)
        if not np.isfinite(scores).all().all():
            raise ValueError("Nonfinite explanation metric")
        for name in LIBS:
            harm = sign*(scores.averaged-scores[name])
            upper = harm.mean()+critical*harm.std(ddof=1)/np.sqrt(n)
            result.append(dict(model="averaged", competitor=name, metric=metric, tasks=n,
                               harm=harm.mean(), upper=upper, critical=critical,
                               better=int((harm < -match.a.EPS).sum()), worse=int((harm > match.a.EPS).sum()),
                               worst=harm.idxmax(), worst_harm=harm.max(),
                               **{f"pass_{m}pp": upper < m/100 for m in (0, 1, 2, 3, 5)}))
    out = pd.DataFrame(result)
    out["family_pass"] = out.pass_3pp.all()
    return out


def tables(rows, registry, hashes, first, own):
    index = {}
    expected = {(t, s, name) for t in registry for s in SEEDS for name in LIBS}
    for row in rows:
        task, seed, name = key = row["task"], row["seed"], row["model"]
        if key not in expected:
            raise ValueError("Unexpected or duplicate measurement")
        expected.remove(key)
        validate(row, registry[task], hashes[task], first[key])
        index[key] = row
    if expected:
        raise ValueError("Missing library measurements")
    for row in own:
        key = row["task"], row["seed"], "averaged"
        if key in index:
            raise ValueError("Duplicate 123 fit")
        index[key] = dict(row, model="tail")
    if set(index) != {(t, s, m) for t in registry for s in SEEDS for m in MODELS}:
        raise ValueError("Incomplete 123 archive")
    tasks = []
    for task, meta in sorted(registry.items()):
        for name in MODELS:
            pair = [dict(index[task, s, name], features=meta["features"], n_test=meta["n_test"])
                    for s in SEEDS]
            line = match.pair(*pair)
            line["model"] = name
            for field in (*bench.METRICS, "cpu"):
                line[field] = np.mean([r[field] for r in pair])
            tasks.append(line)
    frame = pd.DataFrame(tasks)
    frame["rank"] = frame.groupby("task").logloss.rank()
    metrics = [*bench.METRICS, "cpu", "rank"]
    means = frame.groupby("model")[metrics].mean()
    eligible = frame[frame.eligible].groupby("model")[list(match.HARM)].mean()
    loss = frame.pivot(index="task", columns="model", values="logloss")
    predictive = []
    for name in LIBS:
        stats = bench.previous.paired(loss.averaged, loss[name], 1-.05/3)
        predictive.append(dict(model="averaged", reference=name, tasks=len(loss),
                               upper_negative=stats["high"] < 0, loo_negative=stats["loo_high"] < 0,
                               **stats))
    return dict(tasks=frame, means=means.join(eligible).reset_index(), effects=bounds(frame),
                predictive=pd.DataFrame(predictive))


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES} | {
        "archive123": sha256(source.ARCHIVE.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze", "build", "replay"):
        mode.add_argument("--"+flag, action="store_true")
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 62))
    args = parser.parse_args()
    sign, config, registry, hashes, first, joint, previous = setup(args.freeze or args.build or args.replay)
    protocol, archive, manifest = (ROOT / f for f in ("protocol.json", "runs.jsonl.gz", "checksums.json"))
    if args.freeze:
        if any((ROOT / f).exists() for f in (*FILES, "checksums.json")):
            raise FileExistsError("Keep the existing protocol")
        ROOT.mkdir(exist_ok=True, parents=True)
        with protocol.open("xb") as file:
            file.write(encode(sign))
        print(f"Registered {len(first)*4} component fits.")
        return
    if protocol.read_bytes() != encode(sign):
        raise ValueError("Changed sources")
    own = archived(registry, joint, previous)
    if args.build:
        if archive.exists() or manifest.exists():
            raise FileExistsError("Use --replay")
        rows = execute(config, registry, hashes, args.workers)
    else:
        if checksums() != json.loads(manifest.read_bytes()):
            raise ValueError("Changed archives")
        rows = read(archive)
    result = tables(rows, registry, hashes, first, own)
    if args.replay:
        actual = execute(config, registry, hashes, args.workers)
        tables(actual, registry, hashes, first, own)
        for old, new in zip(rows, actual, strict=True):
            if dict(old, cpu=None) != dict(new, cpu=None):
                raise ValueError("Replay mismatch")
        print(f"Reproduced {len(rows)*4} fits and {len(rows)} explanation records.")
    if (args.build or args.replay) and (setup(True)[0] != sign or protocol.read_bytes() != encode(sign)
            or read(source.ARCHIVE) != own):
        raise ValueError("Sources changed during training")
    for name, frame in result.items():
        path = ROOT / (name+".csv")
        blob = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif path.read_bytes() != blob:
            raise ValueError(f"Changed table {name}")
    if args.build:
        archive.write_bytes(gzip.compress(b"".join(map(encode, rows)), mtime=0))
        manifest.write_bytes(encode(checksums()))
    for name in ("means", "effects", "predictive"):
        print(result[name].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
