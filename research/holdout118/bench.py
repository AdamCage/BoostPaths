"""118. Freeze paired inputs, fit the six-path models, audit all results and replay."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

# 078 sets the numerical thread limits before the NumPy and model imports.
from research.validation078 import bench as previous
from research.holdout100 import bench as matched
from research.hybrid071 import run
from boostpaths.compact_six import CompactBoostSix
import numpy as np
import pandas as pd
from scipy.special import expit


ROOT = Path("results/118")
SEEDS = (118011, 118012, 118013)
METHODS = ("joint", "compact_six", *run.BASELINES)
NATIVE = "catboost_native"
SIZE = 2000
IDENTITY = matched.IDENTITY
SHAPE = (*matched.SHAPE, "n_inner", "n_valid")
METRICS = ("logloss", "brier", "auc")
TIMES = ("cpu", "predict")
TABLES = ("tasks", "means", "effects", "strata", "native")
ARTIFACTS = ("protocol.json", "runs.jsonl.gz", *(f"{name}.csv" for name in TABLES))
encode = previous._json
digest = run.digest


def joint_class():
    from boostpaths.paired import PairedTableBoost

    return PairedTableBoost


def signature():
    from . import panel

    files = [Path(f"src/boostpaths/{m}.py") for m in (
        "direction_kernel", "contrast_kernel", "contrast", "pathcontrast", "pulse_kernel",
        "pulse", "shapley", "compact_kernel", "compact", "compact_six", "tail", "tail_tree",
        "retention", "geometry_kernel", "geometry", "geometry_six", "joint", "joint_six", "paired",
    )]
    files += [Path(f"research/{name}") for name in (
        "hybrid071/data.py", "hybrid071/run.py", "hybrid071/baselines.py", "hybrid071/analyze.py",
        "sparse072/run.py", "sparse072/controls.py", "time073/budget.py", "validation078/bench.py",
        "search083/run.py", "holdout100/bench.py", "holdout118/panel.py", "holdout118/bench.py",
        "holdout118/plan.md",
    )]
    files += [Path("env/regularization/uv.lock"), Path("env/regularization/pyproject.toml")]
    tasks = list(panel.tasks())
    cats = list(panel.categorical_tasks())
    if (len(set(tasks)) != len(tasks) or len(tasks) < 2 or len(set(cats)) != len(cats)
            or not set(cats).issubset(tasks)):
        raise ValueError("Invalid task registry")
    cls = joint_class()
    defaults = dict(joint=cls().get_params(), compact_six=CompactBoostSix().get_params())
    if ((matched.baselines.MAX_ROUNDS, matched.baselines.PATIENCE) != (768, 50)
            or any(d["n_estimators"] != 768 or d["patience"] != 50 for d in defaults.values())):
        raise ValueError("Unexpected search budget")
    return dict(tasks=tasks, categorical_tasks=cats, seeds=list(SEEDS), methods=list(METHODS),
                defaults=json.loads(encode(defaults)), native=NATIVE, size=SIZE,
                rows={k: int(panel.metadata(k)["rows"]) for k in tasks},
                files={p.as_posix(): previous._source_hash(p) for p in files})


def environment():
    env = previous.environment()
    env["packages"].update({name: version(name) for name in ("llvmlite", "threadpoolctl")})
    return env


def prepare(task, seed, categorical):
    """Verify one paired design. Only feature matrices and labels leave this process."""
    from . import panel

    d = panel.load_design(task, seed)
    x, y, test, yt = d.x, d.y, d.test, d.yt
    groups, cats = matched._check_features(d)
    if bool(cats) != categorical:
        raise ValueError("Category coverage differs from the registry")
    rows = np.asarray(d.tr_rows), np.asarray(d.test_rows)
    for data, labels, ids in ((x, y, rows[0]), (test, yt, rows[1])):
        if (labels.shape != (len(data),) or not np.array_equal(np.unique(labels), [0, 1])
                or ids.shape != labels.shape or ids.dtype.kind not in "iu"
                or len(np.unique(ids)) != len(ids)):
            raise ValueError("Invalid labels or row indices")
    profiles = run.data._profile_keys(x)
    if (np.intersect1d(*rows).size or np.intersect1d(profiles, run.data._profile_keys(test)).size):
        raise ValueError("Overlapping train and test rows or features")
    train, val = previous.split(x, y, seed)
    if np.intersect1d(profiles[train], profiles[val]).size:
        raise ValueError("Inner split separated identical feature profiles")
    meta = dict(task=task, seed=seed, n_train=len(y), n_test=len(yt), features=x.shape[1],
                groups=d.native_train.shape[1], categorical=len(cats), n_inner=len(train), n_valid=len(val),
                data_hash=digest(x, y, test, yt), rows_hash=digest(*rows),
                groups_hash=digest(groups), split_hash=digest(train, val),
                native_hash=matched._native_hash(d.native_train, y, d.native_test, yt, cats))
    numeric = (x, y, test, yt, train, val, groups, None)
    native = (d.native_train, y, d.native_test, yt, train, val, groups, cats) if cats else None
    return meta, numeric, native


def validate_design(meta, task, seed, categorical, rows):
    if (set(meta) != {"task", "seed", *SHAPE, *IDENTITY}
            or meta["task"] != task or meta["seed"] != seed
            or not all(type(meta[k]) is int for k in SHAPE)
            or not 1 <= meta["groups"] <= meta["features"]
            or not 0 <= meta["categorical"] <= meta["groups"]
            or bool(meta["categorical"]) != categorical or meta["n_test"] < 2
            or meta["n_inner"] < 4 or meta["n_valid"] < 2
            or meta["n_inner"] + meta["n_valid"] != meta["n_train"]
            or meta["n_train"] + meta["n_test"] != rows
            or not all(previous._hash_ok(meta[k]) for k in IDENTITY)):
        raise ValueError("Invalid frozen split")


def freeze():
    if any((ROOT / f).exists() for f in (*ARTIFACTS, "checksums.json")) or any(ROOT.glob("*.part")):
        raise FileExistsError("Keep the existing protocol and results")
    p = signature()
    splits = {}
    for task in p["tasks"]:
        categorical = task in p["categorical_tasks"]
        splits[task] = {}
        for seed in SEEDS:
            meta = prepare(task, seed, categorical)[0]
            validate_design(meta, task, seed, categorical, p["rows"][task])
            splits[task][str(seed)] = meta
    if p != signature():
        raise ValueError("Sources changed during registration")
    registration = dict(p, splits=splits, environment=environment())
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "protocol.json").open("xb") as file:
        file.write((json.dumps(registration, sort_keys=True, indent=2, ensure_ascii=False,
                               allow_nan=False)+"\n").encode())
    print(f"Frozen {len(p['tasks'])} tasks, {len(splits)*len(SEEDS)} paired designs, "
          f"{len(keys(p))} planned fits.")


def locked(training):
    blob = (ROOT / "protocol.json").read_bytes()
    protocol = json.loads(blob)
    env = protocol.pop("environment")
    splits = protocol.pop("splits")
    if protocol != signature() or set(splits) != set(protocol["tasks"]):
        raise ValueError("Frozen sources or panel changed")
    if training and env != environment():
        raise ValueError("Training environment changed")
    for task, designs in splits.items():
        if set(designs) != set(map(str, SEEDS)):
            raise ValueError("Missing or unexpected design")
        for seed in SEEDS:
            validate_design(designs[str(seed)], task, seed, task in protocol["categorical_tasks"],
                            protocol["rows"][task])
    return dict(protocol, splits=splits), sha256(blob).hexdigest()


def fit(name, x, y, tr, val, seed, *, cat_features=None):
    """Training-only interface shared with 119. No test inputs or labels are accepted."""
    tr, val = np.asarray(tr), np.asarray(val)
    if (len(x) != len(y) or any(v.ndim != 1 or v.dtype.kind not in "iu" for v in (tr, val))
            or not len(val) or len(tr)+len(val) != len(y)
            or not np.array_equal(tr, np.setdiff1d(np.arange(len(y)), val))
            or not all(np.array_equal(np.unique(y[v]), [0, 1]) for v in (tr, val))):
        raise ValueError("Expected paired binary train and validation rows")
    if name not in (*METHODS, NATIVE) or (name == NATIVE) != (cat_features is not None):
        raise ValueError("Unexpected estimator or category handling")
    if name != "joint":
        return matched.fit(name, x, y, tr, val, seed, cat_features=cat_features)
    cls = joint_class()
    model = cls(random_state=seed).fit(x, y, validation_indices=val)
    curves = [np.asarray(c, dtype=float) for c in model.validation_curves_]
    if any(c.ndim != 1 or not np.isfinite(c).all() for c in curves):
        raise ValueError("Invalid validation losses")
    info = dict(rounds=np.asarray(model.rounds_).tolist(), weights=np.asarray(model.weights_).tolist(),
                evaluated=list(map(len, curves)), curves_hash=digest(*curves))
    return model, info


def measure(name, inputs, meta, stamp):
    x, y, test, yt, tr, val, groups, cats = inputs
    start = time.process_time()
    model, details = fit(name, x, y, tr, val, meta["seed"], cat_features=cats)
    cpu = time.process_time()-start
    start = time.perf_counter()
    raw = np.asarray(model.decision_function(test), dtype=np.float64)
    duration = time.perf_counter()-start
    if (raw.shape != yt.shape or not np.isfinite(raw).all()
            or digest(tr, val) != meta["split_hash"] or digest(groups) != meta["groups_hash"]
            or (name == NATIVE and matched._native_hash(x, y, test, yt, cats) != meta["native_hash"])
            or (name != NATIVE and digest(x, y, test, yt) != meta["data_hash"])):
        raise ValueError("Invalid test logits or changed worker inputs")
    probabilities = np.asarray(model.predict_proba(test))
    np.testing.assert_allclose(probabilities, np.column_stack((expit(-raw), expit(raw))),
                               rtol=0., atol=1e-12)
    return dict(**meta, model=name, protocol=stamp, cpu=cpu, predict=duration,
                raw_hash=digest(raw), **previous.metrics(raw, yt), **details)


def methods(task, protocol):
    return (*METHODS, NATIVE) if task in protocol["categorical_tasks"] else METHODS


def keys(protocol):
    return [(task, seed, name) for task in protocol["tasks"] for seed in SEEDS
            for name in methods(task, protocol)]


def validate(row, stamp):
    required = {"task", "seed", "model", "protocol", *IDENTITY, *SHAPE, *TIMES, *METRICS,
                "pred_hash", "raw_hash", "curves_hash", "rounds", "weights", "evaluated"}
    if (set(row) != required or row["protocol"] != stamp or row["seed"] not in SEEDS
            or row["model"] not in (*METHODS, NATIVE)
            or (row["model"] == NATIVE and not row["categorical"])
            or not all(previous._hash_ok(row[k]) for k in (*IDENTITY, "curves_hash", "raw_hash", "pred_hash"))
            or not all(0 <= row[k] < np.inf for k in (*TIMES, "logloss"))
            or not all(0 <= row[k] <= 1 for k in ("brier", "auc"))):
        raise ValueError("Invalid result metadata or score")
    if (len(row["rounds"]) != 6 or len(row["evaluated"]) != 6
            or not matched._probabilities(row["weights"], 6)
            or not all(type(n) is int and type(t) is int and 1 <= n <= t <= 768
                       for n, t in zip(row["rounds"], row["evaluated"]))):
        raise ValueError("Invalid six-path diagnostics")


def check_row(row, key, protocol, stamp):
    validate(row, stamp)
    task, seed, name = key
    expected = protocol["splits"][task][str(seed)]
    if name != row["model"] or any(row[k] != v for k, v in expected.items()):
        raise ValueError(f"{key} does not match the frozen design")


def audit(rows, protocol, stamp):
    expected = set(keys(protocol))
    for row in rows:
        key = row["task"], row["seed"], row["model"]
        if key not in expected:
            raise ValueError("Unexpected or duplicate result")
        expected.remove(key)
        check_row(row, key, protocol, stamp)
    if expected:
        raise ValueError(f"Missing {len(expected)} model runs")


def summarize(rows, protocol):
    """Three paired library comparisons and a separate internal comparison."""
    cols = ("task", "model", *SHAPE, *METRICS, *TIMES)
    frame = pd.DataFrame([{k: r[k] for k in cols} for r in rows], columns=cols)
    group = frame.groupby(["task", "model"])
    tasks = group.mean().assign(splits=group.size()).reset_index()
    if not (tasks.splits == len(SEEDS)).all():
        raise ValueError("Incomplete task means")
    primary = tasks.model != NATIVE
    tasks.loc[primary, "rank"] = tasks[primary].groupby("task").logloss.rank()
    means = tasks[primary].groupby("model", as_index=False)[[*METRICS, *TIMES, "rank"]].mean()
    loss = tasks[primary].pivot(index="task", columns="model", values="logloss")
    train_size = tasks[tasks.model == "joint"].set_index("task").loc[loss.index].n_train
    effects, strata = [], []
    for name in METHODS[1:]:
        external = name in run.BASELINES
        level = 1 - .05/(3 if external else 1)
        stats = previous.paired(loss["joint"], loss[name], level)
        upper = stats["high"] < 0
        stable = stats["loo_high"] < 0
        effects.append(dict(model="joint", reference=name, tasks=len(loss),
                            family="libraries" if external else "internal",
                            upper_negative=upper, loo_negative=stable, confirmed=upper and stable, **stats))
        for label, mask in (("small", train_size <= SIZE), ("large", train_size > SIZE)):
            part = loss[mask]
            strata.append(dict(group=label, model="joint", reference=name, tasks=len(part),
                               joint_loss=part["joint"].mean(), reference_loss=part[name].mean(),
                               **matched.contrast(part["joint"], part[name], .95)))
    passed = all(r["confirmed"] for r in effects if r["family"] == "libraries")
    for row in effects:
        row["family_pass"] = passed if row["family"] == "libraries" else row["confirmed"]
    cat = tasks[~primary].set_index("task")
    if set(cat.index) != set(protocol["categorical_tasks"]):
        raise ValueError("Incomplete native CatBoost coverage")
    mixed = loss.catboost.copy()
    mixed.loc[cat.index] = cat.logloss
    native = []
    for label, name, reference in (("categorical", "joint", cat.logloss),
                                   ("categorical", "catboost", cat.logloss),
                                   ("all", "joint", mixed)):
        left = loss.loc[reference.index, name]
        native.append(dict(group=label, model=name, tasks=len(reference),
                           reference=NATIVE if label == "categorical" else "catboost_native_if_categorical",
                           native_tasks=len(cat), native_fits=int(cat.splits.sum()),
                           model_loss=left.mean(), reference_loss=reference.mean(),
                           **matched.contrast(left, reference, .95)))
    return dict(tasks=tasks, means=means, effects=pd.DataFrame(effects),
                strata=pd.DataFrame(strata), native=pd.DataFrame(native))


def report(rows, protocol, stamp, build):
    audit(rows, protocol, stamp)
    tables = summarize(rows, protocol)
    for name, table in tables.items():
        path = ROOT / (name+".csv")
        blob = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if build:
            path.write_bytes(blob)
        elif path.read_bytes() != blob:
            raise ValueError(f"Recalculation mismatch for {name}")
    for name in ("means", "effects", "strata", "native"):
        print(tables[name].round(6).to_string(index=False))


def warm():
    """Prime the compiled code on a small synthetic dataset outside timing windows."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(256, 8))
    y = (x[:, 0]*x[:, 1]+x[:, 2] > 0).astype(np.int8)
    for cls in (joint_class(), CompactBoostSix):
        m = cls(random_state=7, n_estimators=5).fit(x, y, validation_indices=np.arange(50))
        m.decision_function(x[:5])
    for name in run.BASELINES:
        params = matched.configs(name, len(x), 7)[0]
        matched.baselines._train(name, params, x, y, 2)


def cache(key):
    return ROOT / (sha256(encode(key)).hexdigest()+".part")


def checkpoint(key, row):
    path = cache(key)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encode(dict(row=row, sha256=sha256(encode(row)).hexdigest())))
    tmp.replace(path)


def resume(key, protocol, stamp):
    saved = json.loads(cache(key).read_bytes())
    row = saved["row"]
    if saved["sha256"] != sha256(encode(row)).hexdigest():
        raise ValueError("Changed cached fit")
    check_row(row, key, protocol, stamp)
    return row


def designs(protocol):
    """Start larger designs first. Split preparation is shared by all their methods."""
    inputs = [protocol["splits"][t][str(s)] for t in protocol["tasks"] for s in SEEDS]
    return sorted(inputs, key=lambda d: -d["n_train"]*d["features"])


def execute(protocol, stamp, workers, saved=None):
    replay = saved is not None
    prior = {(r["task"], r["seed"], r["model"]): r for r in saved or []}
    expected = keys(protocol)
    records, pending = {}, {}

    def finish():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            key = pending.pop(future)
            row = future.result()
            check_row(row, key, protocol, stamp)
            if replay:
                matched.verify_replay(row, prior[key])
            else:
                checkpoint(key, row)
            records[key] = row
            if len(records) % 10 == 0 or len(records) == len(expected):
                print(f"{len(records)} / {len(expected)}", flush=True)

    warm()
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        for design in designs(protocol):
            task, seed = design["task"], design["seed"]
            categorical = task in protocol["categorical_tasks"]
            order = ("joint", "catboost", "compact_six", "xgboost", "lightgbm")
            if categorical:
                order = (NATIVE, *order)
            numeric = native = None
            for name in order:
                key = task, seed, name
                if not replay and cache(key).exists():
                    records[key] = resume(key, protocol, stamp)
                    continue
                # Bound serialized payloads and references retained by executor futures.
                while len(pending) >= workers + 2:
                    finish()
                if numeric is None:
                    meta, numeric, native = prepare(task, seed, categorical)
                    if meta != design:
                        raise ValueError(f"{task} {seed} differs from the frozen design")
                inputs = native if name == NATIVE else numeric
                pending[pool.submit(measure, name, inputs, design, stamp)] = key
        while pending:
            finish()
    return [records[k] for k in expected]


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in ARTIFACTS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze", "build", "replay"):
        mode.add_argument("--"+arg, action="store_true")
    parser.add_argument("--workers", type=int, default=8)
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
        if json.loads(manifest.read_bytes()) != checksums():
            raise ValueError("Changed result files")
        with gzip.open(archive, "rt", encoding="utf-8") as file:
            saved = list(map(json.loads, file))
        report(saved, protocol, stamp, False)
        if not args.replay:
            return
    rows = execute(protocol, stamp, args.workers, saved)
    if locked(True) != (protocol, stamp):
        raise ValueError("Protocol changed during the run")
    if args.build:
        report(rows, protocol, stamp, True)
        archive.write_bytes(gzip.compress(b"".join(map(encode, rows)), mtime=0))
        manifest.write_bytes(encode(checksums()))
        for key in keys(protocol):
            cache(key).unlink()
    else:
        print(f"Exactly reproduced {len(rows)} fits and prediction digests, excluding timings.")


if __name__ == "__main__":
    main()
