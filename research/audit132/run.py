"""132. Independent six-path refits and paired explanation checks on the 131 panel."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path

# Configure numerical thread limits via the primary benchmark before loading models.
from research.holdout131 import bench
from research.external101 import run as match
import numpy as np
from scipy.special import expit


ROOT = Path("results/132")
MODELS = bench.METHODS
SEEDS = (131011, 131014)
OWN = ("adaptive", "paired")
TABLES = match.TABLES
FILES = ("protocol.json", "runs.jsonl.gz", *(name+".csv" for name in TABLES))
SHARED = ("n_train", "n_test", "features", "groups", "categorical",
          "rows_hash", "groups_hash", "native_hash", "data_hash")
CHECK = (*SHARED, "n_inner", "n_valid", "split_hash", "rounds", "weights",
         "evaluated", "curves_hash", "raw_hash", "pred_hash")
digest, encode = bench.digest, bench.encode

# Only the old scoring and table functions see these slot labels.
SLOTS = dict(zip(SEEDS, match.SEEDS, strict=True))
LABELS = dict(zip(OWN, match.OWN, strict=True)) | {lib: lib for lib in match.LIBS}


def signature(prior):
    files = ("explain079/attribution.py", "compact087/run.py", "external101/run.py",
             "audit132/plan.md", "audit132/run.py")
    return dict(prior=prior, models=list(MODELS), seeds=list(SEEDS),
                files={f: bench.previous._source_hash(Path("research")/f) for f in files})


def prepared(task, config):
    frozen = config["splits"][task][str(SEEDS[0])]
    observed, inputs, _ = bench.prepare(task, SEEDS[0], task in config["categorical_tasks"])
    if observed != frozen:
        raise ValueError(f"{task} does not match the frozen 131 design")
    x, y, test, _, tr, val, groups, _ = inputs
    splits = {SEEDS[0]: (tr, val), SEEDS[1]: bench.previous.split(x, y, SEEDS[1])}
    profile = match.profile(x, y, test, match.design(task, x, test, groups))
    if profile["groups"] != observed["groups"]:
        raise ValueError("Inconsistent source-field grouping")
    meta = {k: observed[k] for k in SHARED}
    meta.update(profile, input_hash=digest(x, y, test, groups),
                splits={str(s): digest(*pair) for s, pair in splits.items()},
                counts={str(s): list(map(len, pair)) for s, pair in splits.items()})
    # No test labels, row IDs or native features are sent to the workers.
    return meta, (x, y, test, groups, splits)


def validate_registry(config, registry):
    if set(registry) != set(config["tasks"]):
        raise ValueError("Changed task coverage")
    for task, meta in registry.items():
        base = config["splits"][task][str(SEEDS[0])]
        if (any(meta[k] != base[k] for k in SHARED)
                or meta["splits"][str(SEEDS[0])] != base["split_hash"]
                or meta["counts"][str(SEEDS[0])] != [base["n_inner"], base["n_valid"]]
                or set(meta["splits"]) != set(meta["counts"]) or set(meta["splits"]) != set(map(str, SEEDS))
                or not all(bench.previous._hash_ok(h) for h in
                           (*meta["splits"].values(), meta["design_hash"], meta["input_hash"]))
                or not all(a >= 4 and b >= 2 and a+b == base["n_train"] for a, b in meta["counts"].values())
                or meta["n_train"] < 8 or meta["n"] != min(match.a.N_TEST, base["n_test"])
                or meta["eligible"] != (meta["groups"] >= 4 and meta["n"] == match.a.N_TEST)):
            raise ValueError(f"Invalid design for {task}")
    if sum(meta["eligible"] for meta in registry.values()) < 2:
        raise ValueError("Need at least two eligible tasks")


def started():
    return any(folder.exists() and any(p.suffix in (".tmp", ".part", ".csv", ".gz")
                or p.name == "checksums.json" for p in folder.iterdir()) for folder in (bench.ROOT, ROOT))


def freeze():
    config, prior = bench.locked(True)
    if started() or (ROOT / "protocol.json").exists():
        raise FileExistsError("Freeze 132 after freezing 131 and before starting either build")
    signature_before = signature(prior)
    registry = {task: prepared(task, config)[0] for task in config["tasks"]}
    validate_registry(config, registry)
    if started() or bench.locked(True) != (config, prior) or signature(prior) != signature_before:
        raise ValueError("Changed inputs or premature training during registration")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "protocol.json").open("xb") as file:
        file.write(encode(dict(**signature_before, registry=registry)))
    extra = [task for task in registry if not registry[task]["eligible"]]
    print(f"Frozen {len(registry)} tasks, {len(registry)-len(extra)} eligible, {len(keys(registry))} fits.")
    print("Descriptive only", extra)


def locked(training):
    config, prior = bench.locked(training)
    blob = (ROOT / "protocol.json").read_bytes()
    protocol = json.loads(blob)
    registry = protocol.pop("registry")
    if protocol != signature(prior):
        raise ValueError("Changed sources or 131 protocol")
    validate_registry(config, registry)
    return config, registry, sha256(blob).hexdigest(), prior


def first_rows(config, prior):
    checks = json.loads((bench.ROOT / "checksums.json").read_bytes())
    if prior != checks["protocol.json"] or checks != bench.checksums():
        raise ValueError("Changed 131 inputs")
    with gzip.open(bench.ROOT / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    bench.audit(rows, config, prior)
    return {(r["task"], r["model"]): r for r in rows
            if r["seed"] == SEEDS[0] and r["model"] in MODELS}


def keys(registry):
    return [(task, s, m) for task in sorted(registry) for s in SEEDS for m in MODELS]


def measure(key, data, meta, stamp):
    task, seed, name = key
    x, y, test, groups, splits = data
    tr, val = splits[seed]
    model, details = bench.fit(name, x, y, tr, val, seed)
    raw = match.a._predict(model.decision_function, test)
    scores = match.collect(task, SLOTS[seed], LABELS[name], model, x, y, test, groups)
    if scores["seed"] != SLOTS[seed] or scores["method"] != LABELS[name]:
        raise ValueError("Unexpected explanation identity")
    if digest(x, y, test, groups) != meta["input_hash"]:
        raise ValueError("Changed worker inputs")
    return dict(task=task, seed=seed, model=name, protocol=stamp,
                **{k: meta[k] for k in SHARED}, n_inner=len(tr), n_valid=len(val),
                split_hash=digest(tr, val), raw_hash=digest(raw),
                pred_hash=digest(np.clip(expit(raw), 1e-15, 1-1e-15)),
                **details, explain=dict(scores, method=name, seed=seed))


def legacy(row):
    """Translate only identifiers for the unchanged scoring code of experiment 101."""
    seed, name = SLOTS[row["seed"]], LABELS[row["model"]]
    return dict(row, seed=seed, model=name, explain=dict(row["explain"], seed=seed, method=name))


def validate(row, key, meta, stamp, first):
    task, seed, name = key
    e = row["explain"]
    checks = (*CHECK, "conditional_hash") if name == "adaptive" else CHECK
    if (set(row) != {"task", "seed", "model", "protocol", "explain", *checks}
            or key != (row["task"], row["seed"], row["model"]) or row["protocol"] != stamp
            or (e["seed"], e["method"]) != (seed, name) or e["raw_hash"] != row["raw_hash"]
            or any(row[k] != meta[k] for k in SHARED)
            or row["split_hash"] != meta["splits"][str(seed)]
            or [row["n_inner"], row["n_valid"]] != meta["counts"][str(seed)]):
        raise ValueError(f"Unpaired measurements for {key}")
    if seed == SEEDS[0] and any(row[k] != first[task, name][k] for k in checks):
        raise ValueError(f"Mismatch with first fit in 131 for {key}")
    hashes = [row["raw_hash"], row["pred_hash"], row["curves_hash"], e["scores_hash"]]
    if name == "adaptive":
        hashes.append(row["conditional_hash"])
    if meta["eligible"]:
        hashes.append(e["mask_hash"])
    if name in OWN:
        hashes.append(e["exact_hash"])
    if (not all(bench.previous._hash_ok(h) for h in hashes)
            or not all(type(v) is int for v in (*row["rounds"], *row["evaluated"]))
            or not bench.matched._probabilities(row["weights"], 6)):
        raise ValueError("Invalid hashes or path diagnostics")
    match.validate(legacy(row), dict(meta, splits={str(SLOTS[s]): meta["splits"][str(s)] for s in SEEDS}))


def tables(rows, registry, stamp, first):
    expected = set(keys(registry))
    if set(first) != {(task, name) for task in registry for name in MODELS}:
        raise ValueError("Incomplete 131 reference")
    for row in rows:
        key = row["task"], row["seed"], row["model"]
        if key not in expected:
            raise ValueError("Unexpected or duplicate fit")
        expected.remove(key)
        validate(row, key, registry[key[0]], stamp, first)
    if expected:
        raise ValueError("Missing explanation fits")
    old = {task: dict(meta, splits={str(SLOTS[s]): meta["splits"][str(s)] for s in SEEDS})
           for task, meta in registry.items()}
    result = match.tables([legacy(r) for r in rows], old)
    current = {old: new for new, old in LABELS.items()}
    for name in ("tasks", "summary", "coalitions"):
        result[name]["model"] = result[name].model.replace(current)
    result["effects"]["competitor"] = result["effects"].competitor.replace(current)
    result["coalitions"]["seed"] = result["coalitions"].seed.map({t: s for s, t in SLOTS.items()})
    result["effects"].insert(0, "model", "adaptive")
    return result


def cache(key):
    return ROOT / (sha256(encode(key)).hexdigest()+".part")


def save(key, row):
    path = cache(key)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encode(dict(row=row, sha256=sha256(encode(row)).hexdigest())))
    tmp.replace(path)


def resume(key):
    saved = json.loads(cache(key).read_bytes())
    if saved["sha256"] != sha256(encode(saved["row"])).hexdigest():
        raise ValueError("Changed cached fit")
    return saved["row"]


def execute(config, registry, stamp, first, workers, saved=None):
    prior = {(r["task"], r["seed"], r["model"]): r for r in saved or []}
    expected = keys(registry)
    records, pending = {}, {}

    def finish():
        ready, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in ready:
            key = pending.pop(future)
            row = future.result()
            validate(row, key, registry[key[0]], stamp, first)
            if saved is not None:
                if encode(row) != encode(prior[key]):
                    raise ValueError(f"Replay mismatch for {key}")
            else:
                save(key, row)
            records[key] = row
            if len(records) % 10 == 0 or len(records) == len(expected):
                print(f"{len(records)} / {len(expected)}", flush=True)

    order = sorted(registry, key=lambda t: -registry[t]["n_train"]*registry[t]["features"])
    with ProcessPoolExecutor(workers) as pool:
        for task in order:
            data = None
            for key in keys([task]):
                if saved is None and cache(key).exists():
                    row = resume(key)
                    validate(row, key, registry[task], stamp, first)
                    records[key] = row
                    continue
                while len(pending) >= workers + 2:
                    finish()
                if data is None:
                    meta, data = prepared(task, config)
                    if meta != registry[task]:
                        raise ValueError(f"Changed design for {task}")
                pending[pool.submit(measure, key, data, registry[task], stamp)] = key
        while pending:
            finish()
    return [records[k] for k in expected]


def checksums():
    hashes = {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}
    hashes["131"] = sha256((bench.ROOT / "checksums.json").read_bytes()).hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze", "build", "replay"):
        mode.add_argument("--"+flag, action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1 or (os.name == "nt" and args.workers > 61):
        parser.error("Use a positive worker count, at most 61 on Windows")
    if args.freeze:
        freeze()
        return
    config, registry, stamp, prior = locked(args.build or args.replay)
    first = first_rows(config, prior)
    archive = ROOT / "runs.jsonl.gz"
    manifest = ROOT / "checksums.json"
    if args.build:
        if manifest.exists():
            raise FileExistsError("Use --replay to verify a completed audit")
        rows = execute(config, registry, stamp, first, args.workers)
    else:
        if checksums() != json.loads(manifest.read_bytes()):
            raise ValueError("Changed audit files")
        with gzip.open(archive, "rt", encoding="utf-8") as file:
            rows = list(map(json.loads, file))
    result = tables(rows, registry, stamp, first)
    if args.replay:
        execute(config, registry, stamp, first, args.workers, rows)
    if args.build or args.replay:
        if (locked(True) != (config, registry, stamp, prior)
                or first_rows(config, prior) != first):
            raise ValueError("Sources or reference fits changed during the audit")
    for name in TABLES:
        blob = result[name].to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        path = ROOT / (name+".csv")
        if args.build:
            path.write_bytes(blob)
        elif path.read_bytes() != blob:
            raise ValueError(f"Recalculation mismatch for {name}")
    if args.build:
        archive.write_bytes(gzip.compress(b"".join(map(encode, rows)), mtime=0))
        manifest.write_bytes(encode(checksums()))
        for key in keys(registry):
            cache(key).unlink()
    elif args.replay:
        print(f"Exactly reproduced {len(rows)} fits and attribution records.")
    for table in ("summary", "effects"):
        print(result[table].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
