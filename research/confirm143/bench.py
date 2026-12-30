"""143. Joint registration, execution and replay of the four repeated classifiers."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import time

# The 131 imports configure OpenMP and BLAS before importing NumPy.
from research.holdout131 import bench as origin
from research.external101 import run as match
from boostpaths.concentrated import ConcentratedTableBoost
import numpy as np
from scipy.special import expit


ROOT = Path("results/143")
ARTIFACTS = ("protocol.json", "runs.jsonl.gz")
OUTERS = SEEDS = (143011, 143012, 143013)
LIBS = match.LIBS
OWN = "concentrated"
METHODS = (OWN, *LIBS)
TIMES = ("cpu", "predict_cpu", "explain_cpu", "permutation_cpu", "exact_cpu")
METRICS = ("logloss", "brier", "auc")
SHARED = ("task", "part", "outer", "n_train", "n_test", "features", "groups", "categorical",
          "n", "eligible", "groups_hash", "rows_hash", "native_hash", "data_hash", "design_hash")
PART = ("seed", "n_inner", "n_valid", "split_hash", "curves_hash", "rounds", "weights", "evaluated",
        "raw_hash", "pred_hash", *METRICS)
HASHES = ("curves_hash", "weights_hash", "rounds_hash", "explain_hash")
FIELDS = (*SHARED, "seed", "model", "protocol", "components", "split_hash", "raw_hash", "pred_hash",
          "explain", "run_hash", *HASHES, *METRICS, *TIMES[:-1])
encode, digest, previous = origin.encode, origin.digest, origin.previous
environment = origin.environment


def slots(outer):
    return outer, outer+3


def seeds(seed):
    return seed, seed+1000, seed+2000


def classifier(seed, **kwargs):
    return ConcentratedTableBoost(random_state=seed, repeats=3, threshold=.65, **kwargs)


def files():
    paths = [Path(f"src/boostpaths/{m}.py") for m in (
        "__init__", "direction_kernel", "contrast_kernel", "contrast", "pathcontrast", "pulse_kernel",
        "pulse", "shapley", "compact_kernel", "compact", "compact_six", "tail", "tail_tree",
        "retention", "geometry_kernel", "geometry", "geometry_six", "joint", "joint_six", "paired",
        "adaptive_table", "adaptive_paths", "adaptive_split", "adaptive_kernel", "averaged", "concentrated",
    )]
    paths += [Path(f"research/{name}") for name in (
        "hybrid071/data.py", "hybrid071/run.py", "hybrid071/baselines.py", "hybrid071/analyze.py",
        "sparse072/run.py", "sparse072/controls.py", "time073/budget.py", "validation078/bench.py",
        "search083/run.py", "holdout100/bench.py", "holdout118/bench.py",
        "holdout131/panel.py", "holdout131/bench.py", "explain079/attribution.py", "explain079/run.py",
        "explain079/report.py", "compact087/run.py", "compact087/report.py", "external101/run.py",
        "confirm143/bench.py", "confirm143/training.md", "confirm143/plan.md", "confirm143/stats.py",
        "confirm143/panel.py", "confirm143/part_a.py", "confirm143/part_b.py",
        "confirm143/select_a.md", "confirm143/select_b.md",
        "confirm143/sources_a.md", "confirm143/sources_b.md",
    )]
    paths += [Path("env/regularization/uv.lock"), Path("env/regularization/pyproject.toml")]
    return paths


def signature():
    from . import panel

    tasks, cats = list(panel.tasks()), list(panel.categorical_tasks())
    parts = {t: panel.part(t) for t in tasks}
    if (len(set(tasks)) != len(tasks) or len(tasks) < 2 or len(set(cats)) != len(cats)
            or not set(cats).issubset(tasks) or set(parts.values()) != {"a", "b"}):
        raise ValueError("Invalid task registry")
    spec = classifier(0).get_params()
    limits = origin.matched.baselines
    if ((limits.MAX_ROUNDS, limits.PATIENCE, spec["n_estimators"], spec["patience"]) != (768, 50, 768, 50)
            or any(tuple(classifier(s).seeds()) != seeds(s) for outer in OUTERS for s in slots(outer))):
        raise ValueError("Unexpected search budget or repetition rule")
    return dict(tasks=tasks, parts=parts, categorical_tasks=cats, seeds=list(OUTERS), methods=list(METHODS),
                defaults=spec, rows={k: int(panel.metadata(k)["rows"]) for k in tasks},
                files={p.as_posix(): previous._source_hash(p) for p in files()})


def prepare(task, outer, categorical):
    """Keep row IDs local to the parent. Verify field blocks against native values."""
    from . import panel

    d = panel.load_design(task, outer)
    x, y, test, yt = d.x, d.y, d.test, d.yt
    groups, cats = origin.matched._check_features(d)
    if bool(cats) != categorical:
        raise ValueError("Category coverage differs from the registry")
    rows = np.asarray(d.tr_rows), np.asarray(d.test_rows)
    for data, labels, ids in ((x, y, rows[0]), (test, yt, rows[1])):
        if (labels.shape != (len(data),) or not np.array_equal(np.unique(labels), [0, 1])
                or ids.shape != labels.shape or ids.dtype.kind not in "iu"
                or len(np.unique(ids)) != len(ids)):
            raise ValueError("Invalid labels or row indices")
    profiles = origin.run.data._profile_keys(x)
    if (np.intersect1d(*rows).size or np.intersect1d(profiles, origin.run.data._profile_keys(test)).size):
        raise ValueError("Overlapping train and test rows or features")
    splits = {j: previous.split(x, y, j) for s in slots(outer) for j in seeds(s)}
    for tr, val in splits.values():
        if (np.intersect1d(profiles[tr], profiles[val]).size
                or not np.array_equal(tr, np.setdiff1d(np.arange(len(y)), val))
                or len(tr)+len(val) != len(y) or len(tr) < 4
                or any(not np.array_equal(np.unique(y[v]), [0, 1]) for v in (tr, val))):
            raise ValueError("Invalid inner partition")
    report = match.profile(x, y, test, match.design(task, x, test, groups))
    if not report["eligible"] or report["groups"] != d.native_train.shape[1]:
        raise ValueError("Need four source fields and 32 test rows")
    meta = dict(task=task, outer=outer, part=panel.part(task), n_train=len(y), n_test=len(yt),
                features=x.shape[1], categorical=len(cats), data_hash=digest(x, y, test, yt),
                rows_hash=digest(*rows), groups_hash=digest(groups), **report,
                native_hash=origin.matched._native_hash(d.native_train, y, d.native_test, yt, cats),
                splits={str(j): digest(*pair) for j, pair in splits.items()},
                counts={str(j): list(map(len, pair)) for j, pair in splits.items()})
    numeric = (x, y, test, yt, groups, splits)
    native = (d.native_train, y, d.native_test, yt, cats, splits) if cats else None
    return meta, numeric, native


def validate_design(d, task, outer, p):
    expected = {str(j) for s in slots(outer) for j in seeds(s)}
    if (set(d) != {*SHARED, "splits", "counts"} or (d["task"], d["outer"]) != (task, outer)
            or d["part"] != p["parts"][task] or d["eligible"] is not True
            or not all(type(d[k]) is int for k in ("n_train", "n_test", "features", "groups", "categorical", "n"))
            or not 4 <= d["groups"] <= d["features"] or not 0 <= d["categorical"] <= d["groups"]
            or bool(d["categorical"]) != (task in p["categorical_tasks"])
            or not 32 == d["n"] <= d["n_test"] or d["n_train"] < 8
            or d["n_train"]+d["n_test"] != p["rows"][task]
            or set(d["splits"]) != expected or set(d["counts"]) != expected
            or not all(previous._hash_ok(v) for v in d["splits"].values())
            or not all(previous._hash_ok(v) for k, v in d.items() if k.endswith("_hash"))
            or not all(type(a) is int and type(b) is int and a >= 4 and b >= 2 and a+b == d["n_train"]
                       for a, b in d["counts"].values())):
        raise ValueError(f"Invalid design for {task}/{outer}")


def keys(p):
    return [(t, o, s, m) for t in p["tasks"] for o in OUTERS for s in slots(o) for m in METHODS]


def freeze():
    if any((ROOT / f).exists() for f in (*ARTIFACTS, "checksums.json")) or any(ROOT.glob("*.part")):
        raise FileExistsError("Keep the existing protocol and results")
    p = signature()
    splits = {}
    for task in p["tasks"]:
        splits[task] = {}
        for outer in OUTERS:
            meta = prepare(task, outer, task in p["categorical_tasks"])[0]
            validate_design(meta, task, outer, p)
            splits[task][str(outer)] = meta
    if p != signature():
        raise ValueError("Sources changed during registration")
    registration = dict(p, splits=splits, environment=environment())
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "protocol.json").open("xb") as file:
        file.write((json.dumps(registration, sort_keys=True, indent=2, ensure_ascii=False,
                               allow_nan=False)+"\n").encode())
    print(f"Frozen {len(splits)} tasks, {len(splits)*3} designs, {len(keys(p))} runs, "
          f"{3*len(keys(p))} six-path fits.")


def locked(training=False):
    blob = (ROOT / "protocol.json").read_bytes()
    p = json.loads(blob)
    env = p.pop("environment")
    splits = p.pop("splits")
    if p != signature() or set(splits) != set(p["tasks"]):
        raise ValueError("Frozen sources or panel changed")
    if training and env != environment():
        raise ValueError("Training environment changed")
    for task, designs in splits.items():
        if set(designs) != set(map(str, OUTERS)):
            raise ValueError("Missing or unexpected design")
        for outer in OUTERS:
            validate_design(designs[str(outer)], task, outer, p)
    return dict(p, splits=splits), sha256(blob).hexdigest()


class Average:
    """Arithmetic mean of three raw library logits, before the sigmoid."""

    def __init__(self, models):
        if len(models) != 3:
            raise ValueError("Expected three classifiers")
        self.components_ = models

    def decision_function(self, x):
        return np.mean([m.decision_function(x) for m in self.components_], axis=0, dtype=np.float64)

    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return np.column_stack((1-p, p))


def fit(name, x, y, groups, splits, seed):
    """Only training rows and their pre-registered inner splits enter this interface."""
    members = seeds(seed)
    if name == OWN:
        model = classifier(seed).fit(x, y, groups=groups, validation_splits=[splits[j][1] for j in members])
        if (not np.array_equal(model.groups_, groups) or len(model.components_) != 3
                or not np.array_equal(model.rounds_, np.concatenate([m.rounds_ for m in model.components_]))
                or not np.array_equal(model.weights_, np.concatenate([m.weights_ for m in model.components_])/3)):
            raise ValueError("Invalid public ensemble")
        details = []
        for j, m in zip(members, model.components_, strict=True):
            curves = m.validation_curves_
            if m.random_state != j or not all(c.ndim == 1 and np.isfinite(c).all() for c in curves):
                raise ValueError("Invalid public component")
            details.append(dict(rounds=m.rounds_.tolist(), weights=m.weights_.tolist(),
                                evaluated=list(map(len, curves)), curves_hash=digest(*curves),
                                conditional_hash=origin.conditional_hash(m.conditional_, m.rounds_)))
        return model, details
    if name not in LIBS:
        raise ValueError("Unexpected estimator")
    fitted = [origin.fit(name, x, y, *splits[j], j) for j in members]
    return Average([m for m, _ in fitted]), [d for _, d in fitted]


class Meter:
    """Time the original 079 permutation calls without changing collect or making a second pass."""

    def __init__(self, model, meta):
        self.model = model
        n, g = meta["n"], meta["groups"]
        width = g-1
        chunk = match.a.BATCH // width
        self.sequence = [meta["n_test"], n, 4]
        self.sequence.extend(width*min(chunk, 32*n-i) for i in range(0, 32*n, chunk))
        self.calls = 0
        self.exact = []

    def decision_function(self, x):
        i = self.calls
        self.calls += 1
        if i < len(self.sequence) and len(x) != self.sequence[i]:
            raise ValueError("Unexpected permutation batch")
        if i == 1:
            self.start = time.process_time()
        f = self.model.decision_function(x)
        if i == len(self.sequence)-1:
            self.permutation_cpu = time.process_time()-self.start
        return f

    def explain(self, x, *, reference, groups=None):
        start = time.process_time()
        result = self.model.explain(x, reference=reference, groups=groups)
        if groups is not None and len(x) == match.a.N_TEST:
            self.exact.append(time.process_time()-start)
        return result


def attribution(model, meta, name, seed, x, y, test, groups):
    meter = Meter(model, meta)
    label = "tail" if name == OWN else name
    slot = match.SEEDS[slots(meta["outer"]).index(seed)]
    start = time.process_time()
    e = match.collect(meta["task"], slot, label, meter, x, y, test, groups)
    times = dict(explain_cpu=time.process_time()-start, permutation_cpu=meter.permutation_cpu)
    if (e["seed"] != slot or e["method"] != label or meter.calls < len(meter.sequence)
            or len(meter.exact) != (4 if name == OWN else 0)):
        raise ValueError("Unexpected explanation identity or invocation count")
    if name == OWN:
        times["exact_cpu"] = sum(meter.exact)
    return dict(e, seed=seed, method=name), times


def checksum(obj):
    return sha256(encode(obj)).hexdigest()


def stable(row):
    return {k: v for k, v in row.items() if k not in (*TIMES, "run_hash")}


def hashes(parts, e):
    return dict(curves_hash=checksum([p["curves_hash"] for p in parts]),
                weights_hash=checksum([p["weights"] for p in parts]),
                rounds_hash=checksum([p["rounds"] for p in parts]), explain_hash=checksum(e))


def measure(key, data, meta, stamp):
    task, outer, seed, name = key
    x, y, test, yt, groups, splits = data
    start = time.process_time()
    model, details = fit(name, x, y, groups, splits, seed)
    cpu = time.process_time()-start
    start = time.process_time()
    raw = match.a._predict(model.decision_function, test)
    predict_cpu = time.process_time()-start
    np.testing.assert_allclose(model.predict_proba(test), np.column_stack((expit(-raw), expit(raw))),
                               rtol=0., atol=1e-12)
    components, logits = [], []
    for j, m, d in zip(seeds(seed), model.components_, details, strict=True):
        tr, val = splits[j]
        f = match.a._predict(m.decision_function, test)
        logits.append(f)
        components.append(dict(seed=j, n_inner=len(tr), n_valid=len(val), split_hash=digest(tr, val),
                               raw_hash=digest(f), **d, **previous.metrics(f, yt)))
    np.testing.assert_allclose(raw, np.mean(logits, axis=0, dtype=np.float64), rtol=0., atol=1e-10)
    e, times = attribution(model, meta, name, seed, x, y, test, groups)
    if ((task, outer) != (meta["task"], meta["outer"]) or digest(x, y, test, yt) != meta["data_hash"]
            or digest(groups) != meta["groups_hash"] or digest(raw) != e["raw_hash"]):
        raise ValueError("Changed inputs or explanation logits")
    row = dict(**{k: meta[k] for k in SHARED}, seed=seed, model=name, protocol=stamp,
               cpu=cpu, predict_cpu=predict_cpu, **times, components=components, explain=e,
               raw_hash=digest(raw), split_hash=components[0]["split_hash"], **hashes(components, e),
               **previous.metrics(raw, yt))
    if name == OWN:
        row["keep"] = model.field_retention_.tolist()
    row["run_hash"] = checksum(stable(row))
    return row


def legacy(row):
    """Translate only the two slot labels and method name for 101's original scorer."""
    i = slots(row["outer"]).index(row["seed"])
    label = "tail" if row["model"] == OWN else row["model"]
    slot = match.SEEDS[i]
    return dict(row, model=label, seed=slot, explain=dict(row["explain"], method=label, seed=slot))


def pair(a, b):
    if (any(a[k] != b[k] for k in (*SHARED, "model", "protocol"))
            or (a["seed"], b["seed"]) != slots(a["outer"])):
        raise ValueError("Expected the two ordered runs on the same design")
    return dict(match.pair(legacy(a), legacy(b)), model=a["model"])


def valid_score(r):
    return (0 <= r["logloss"] < np.inf and 0 <= r["auc"] <= 1 and 0 <= r["brier"] <= 1
            and all(previous._hash_ok(r[k]) for k in ("raw_hash", "pred_hash")))


def check_row(row, key, protocol, stamp):
    task, outer, seed, name = key
    own = name == OWN
    d = protocol["splits"][task][str(outer)]
    required = {*FIELDS, "exact_cpu", "keep"} if own else set(FIELDS)
    if (set(row) != required or row["protocol"] != stamp
            or name not in METHODS or seed not in slots(outer)
            or row["model"] != name or row["seed"] != seed or any(row[k] != d[k] for k in SHARED)
            or row["split_hash"] != d["splits"][str(seed)] or not valid_score(row)
            or not all(0 <= row[k] < np.inf for k in TIMES if k in row)
            or row["permutation_cpu"]+row.get("exact_cpu", 0) > row["explain_cpu"]+1e-8
            or len(row["components"]) != 3):
        raise ValueError(f"{key} does not match the frozen design or score")
    fields = {*PART, "conditional_hash"} if own else set(PART)
    for j, p in zip(seeds(seed), row["components"], strict=True):
        if (set(p) != fields or p["seed"] != j or not valid_score(p)
                or not previous._hash_ok(p["curves_hash"])
                or (own and not previous._hash_ok(p["conditional_hash"]))
                or p["split_hash"] != d["splits"][str(j)]
                or [p["n_inner"], p["n_valid"]] != d["counts"][str(j)]
                or not origin.matched._probabilities(p["weights"], 6)
                or len(p["rounds"]) != 6 or len(p["evaluated"]) != 6
                or not all(type(a) is int and type(b) is int and 1 <= a <= b <= 768
                           for a, b in zip(p["rounds"], p["evaluated"]))):
            raise ValueError(f"Invalid component {j} for {key}")
    if own and (len(row["keep"]) != d["groups"] or not all(0 <= v <= 1 for v in row["keep"])):
        raise ValueError("Invalid group retention")
    e = row["explain"]
    h = ("scores_hash", "mask_hash", "exact_hash") if own else ("scores_hash", "mask_hash")
    if (e["method"] != name or e["seed"] != seed or not all(previous._hash_ok(e[k]) for k in h)
            or any(row[k] != v for k, v in hashes(row["components"], e).items())
            or row["run_hash"] != checksum(stable(row))):
        raise ValueError(f"Corrupt run or explanation for {key}")
    first = row["components"][0]
    info = dict(legacy(row), **{k: first[k] for k in ("rounds", "weights", "evaluated")})
    labels = {str(label): d["splits"][str(j)] for j, label in zip(slots(outer), match.SEEDS, strict=True)}
    match.validate(info, dict(d, splits=labels))


def audit(rows, protocol, stamp):
    expected = keys(protocol)
    if len(rows) != len(expected):
        raise ValueError("Incomplete coverage")
    for key, row in zip(expected, rows, strict=True):
        check_row(row, key, protocol, stamp)


def verify_replay(row, prior):
    if encode(stable(row)) != encode(stable(prior)) or row["run_hash"] != prior["run_hash"]:
        raise ValueError(f"Replay mismatch for {row['task']}/{row['seed']}/{row['model']}")


def warm():
    """Compile the synthetic training and explanation paths outside all reported times."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(256, 8))
    y = (x[:, 0]*x[:, 1]+x[:, 2] > 0).astype(np.int8)
    groups = np.arange(x.shape[1])
    model = classifier(7, n_estimators=5)
    model.fit(x, y, groups=groups, validation_splits=[np.arange(i, i+50) for i in range(3)])
    model.decision_function(x[:5])
    model.explain(x[:2], reference=x[0], groups=groups)
    for name in LIBS:
        params = origin.matched.configs(name, len(x), 7)[0]
        origin.matched.baselines._train(name, params, x, y, 2)


def cache(key):
    return ROOT / (checksum(key)+".part")


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def checkpoint(key, row):
    atomic(cache(key), encode(dict(row=row, sha256=checksum(row))))


def resume(key, protocol, stamp):
    saved = json.loads(cache(key).read_bytes())
    row = saved["row"]
    if saved["sha256"] != checksum(row):
        raise ValueError("Changed cached fit")
    check_row(row, key, protocol, stamp)
    return row


def execute(protocol, stamp, workers, saved=None):
    expected = keys(protocol)
    replay = saved is not None
    prior = dict(zip(expected, saved, strict=True)) if replay else {}
    pending = {}
    records = {k: resume(k, protocol, stamp) for k in expected if not replay and cache(k).exists()}
    if records:
        print(f"Verified {len(records)} cached records.", flush=True)
    if len(records) == len(expected):
        return [records[k] for k in expected]

    def finish():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            key = pending.pop(future)
            row = future.result()
            check_row(row, key, protocol, stamp)
            if replay:
                verify_replay(row, prior[key])
            else:
                checkpoint(key, row)
            records[key] = row
            if len(records) % 10 == 0 or len(records) == len(expected):
                print(f"{len(records)} / {len(expected)}", flush=True)

    designs = [protocol["splits"][t][str(s)] for t in protocol["tasks"] for s in OUTERS]
    designs.sort(key=lambda d: -d["n_train"]*d["features"])
    warm()
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        for d in designs:
            task, outer = d["task"], d["outer"]
            numeric = None
            # Start the costlier estimators first, bound outstanding input buffers.
            for name in (OWN, "catboost", "xgboost", "lightgbm"):
                for seed in slots(outer):
                    key = task, outer, seed, name
                    if key in records:
                        continue
                    while len(pending) >= workers+2:
                        finish()
                    if numeric is None:
                        meta, numeric, native = prepare(task, outer, task in protocol["categorical_tasks"])
                        del native
                        if meta != d:
                            raise ValueError(f"Changed design for {task}/{outer}")
                    pending[pool.submit(measure, key, numeric, d, stamp)] = key
        while pending:
            finish()
    return [records[k] for k in expected]


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in ARTIFACTS}


def _read(protocol, stamp):
    if json.loads((ROOT / "checksums.json").read_bytes()) != checksums():
        raise ValueError("Changed result hashes")
    with gzip.open(ROOT / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    audit(rows, protocol, stamp)
    return rows


def read():
    """Return all checked measurements in (task, outer, seed, model) order."""
    return _read(*locked(False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze", "build", "replay"):
        mode.add_argument("--"+flag, action="store_true")
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    if args.workers < 1 or (os.name == "nt" and args.workers > 61):
        parser.error("Use a positive worker count, at most 61 on Windows")
    if args.freeze:
        freeze()
        return
    protocol, stamp = locked(args.build or args.replay)
    archive = ROOT / "runs.jsonl.gz"
    manifest = ROOT / "checksums.json"
    if args.build:
        if manifest.exists():
            raise FileExistsError("Use --replay to verify a completed run")
        saved = None
    else:
        saved = _read(protocol, stamp)
        if not args.replay:
            print(f"Verified {len(saved)} records and all registered identities.")
            return
    rows = execute(protocol, stamp, args.workers, saved)
    audit(rows, protocol, stamp)
    if locked(True) != (protocol, stamp):
        raise ValueError("Protocol changed during the run")
    if args.build:
        atomic(archive, gzip.compress(b"".join(map(encode, rows)), mtime=0))
        atomic(manifest, encode(checksums()))
        _read(protocol, stamp)
        for key in keys(protocol):
            cache(key).unlink()
        print(f"Archived {len(rows)} runs, {3*len(rows)} six-path fits.")
    else:
        if _read(protocol, stamp) != saved:
            raise ValueError("Archive changed during replay")
        print(f"Exactly reproduced {len(rows)} records, excluding CPU timings.")


if __name__ == "__main__":
    main()
