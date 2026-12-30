"""100. Freeze sources, fit paired six-path classifiers and replay every prediction digest."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

# These imports limit BLAS and OpenMP threads before loading NumPy.
from research.validation078 import bench as previous
from research.hybrid071 import run, baselines
from research.search083.run import configs
from research.sparse072.controls import _Control
from boostpaths.compact_six import CompactBoostSix
from boostpaths.pathcontrast import path_weights
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


ROOT = Path("results/100")
SEEDS = (100011, 100012, 100013)
METHODS = ("tail", "compact_six", *run.BASELINES)
NATIVE = "catboost_native"
SIZE = 2000
TABLES = ("tasks", "means", "effects", "strata", "native")
ARTIFACTS = ("protocol.json", "runs.jsonl.gz", *(f"{name}.csv" for name in TABLES))
IDENTITY = ("data_hash", "split_hash", "groups_hash", "native_hash", "rows_hash")
SHAPE = ("n_train", "n_test", "features", "groups", "categorical")


def signature():
    from boostpaths.tail import TailBoost
    from . import panel

    files = [Path(f"src/boostpaths/{m}.py") for m in (
        "direction_kernel", "contrast_kernel", "contrast", "pathcontrast", "pulse_kernel",
        "pulse", "shapley", "compact_kernel", "compact", "compact_six", "tail", "tail_tree",
        "retention",
    )]
    files += [Path(f"research/{name}") for name in (
        "hybrid071/data.py", "hybrid071/run.py", "hybrid071/baselines.py", "hybrid071/analyze.py",
        "sparse072/run.py", "sparse072/controls.py", "time073/budget.py", "validation078/bench.py",
        "search083/run.py", "explain079/attribution.py", "compact087/run.py",
        "external101/run.py", "external101/plan.md",
        "holdout100/panel.py", "holdout100/bench.py", "holdout100/plan.md",
    )]
    files += [Path("env/regularization/uv.lock"), Path("env/regularization/pyproject.toml")]
    tasks = list(panel.tasks())
    cats = list(panel.categorical_tasks())
    if (len(set(tasks)) != len(tasks) or len(tasks) < 2 or len(set(cats)) != len(cats)
            or not set(cats).issubset(tasks)):
        raise ValueError("Invalid task registry")
    return dict(tasks=tasks, categorical_tasks=cats, seeds=list(SEEDS), methods=list(METHODS),
                defaults=dict(tail=TailBoost().get_params(), compact_six=CompactBoostSix().get_params()),
                native=NATIVE, size=SIZE, rows={k: int(panel.metadata(k)["rows"]) for k in tasks},
                files={p.as_posix(): previous._source_hash(p) for p in files})


def freeze():
    if any((ROOT / f).exists() for f in (*ARTIFACTS, "checksums.json")) or any(ROOT.glob("*.part")):
        raise FileExistsError("Keep the existing protocol and results")
    registration = dict(signature(), environment=previous.environment())
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "protocol.json").open("xb") as file:
        file.write((json.dumps(registration, sort_keys=True, indent=2, ensure_ascii=False)+"\n").encode())
    print(f"Frozen {len(registration['tasks'])} tasks including "
          f"{len(registration['categorical_tasks'])} categorical tasks")


def locked(training):
    blob = (ROOT / "protocol.json").read_bytes()
    protocol = json.loads(blob)
    env = protocol.pop("environment")
    if protocol != signature():
        raise ValueError("Frozen sources or panel changed")
    if training and env != previous.environment():
        raise ValueError("Training environment changed")
    return protocol, sha256(blob).hexdigest()


def _probabilities(v, size):
    v = np.asarray(v)
    return (v.shape == (size,) and np.all(v >= 0)
            and np.isclose(v.sum(), 1., atol=1e-10, rtol=0))


def fit(name, x, y, tr, val, seed, *, cat_features=None):
    """Use only the outer training rows. Return one estimator with decision_function."""
    if (len(tr) + len(val) != len(y) or not len(val)
            or not np.array_equal(tr, np.setdiff1d(np.arange(len(y)), val))):
        raise ValueError("Expected the sorted complement of the validation split")
    if name in ("tail", "compact_six"):
        from boostpaths.tail import TailBoost

        cls = TailBoost if name == "tail" else CompactBoostSix
        model = cls(random_state=seed).fit(x, y, validation_indices=val)
        rounds, weights, curves = model.rounds_, model.weights_, model.validation_curves_
    else:
        native = name == NATIVE
        library = "catboost" if native else name
        if library not in run.BASELINES:
            raise ValueError("Unknown estimator")
        settings = configs(library, len(tr), seed)
        if native:
            if not cat_features or not isinstance(x, pd.DataFrame):
                raise ValueError("Native CatBoost needs categorical columns")
            settings = [dict(p, cat_features=list(cat_features)) for p in settings]
            inner, valid = (x.iloc[tr], y[tr]), (x.iloc[val], y[val])
        else:
            inner, valid = (x[tr], y[tr]), (x[val], y[val])
        curves = []
        for config in settings:
            tuned, curve = baselines._train(library, config, *inner, baselines.MAX_ROUNDS, valid)
            curves.append(np.asarray(curve, dtype=float))
            del tuned
        del inner, valid
        rounds, weights = path_weights(curves, len(val))
        paths = tuple(baselines._train(library, p, x, y, int(n))[0]
                      for p, n in zip(settings, rounds, strict=True))
        model = _Control(library, paths, weights)
    if any(not np.isfinite(c).all() for c in curves):
        raise ValueError("Nonfinite validation loss")
    info = dict(rounds=np.asarray(rounds).tolist(), weights=np.asarray(weights).tolist(),
                evaluated=list(map(len, curves)), curves_hash=run.digest(*curves))
    if name == "tail":
        tails = model.tail_weights_
        if not all(_probabilities(v, int(n)) for v, n in zip(tails, rounds, strict=True)):
            raise ValueError("Invalid conditional tail weights")
        info.update(tail_hash=run.digest(*tails), gap=float(model.gap_), iterations=int(model.n_iter_))
    return model, info


def _check_features(design):
    """Verify that each encoded block represents its own native field, in row order."""
    tr, te = design.native_train, design.native_test
    cats = list(map(int, design.cat_features))
    groups = np.asarray(design.groups)
    if (not tr.columns.equals(te.columns) or not tr.columns.is_unique
            or len(cats) != len(set(cats)) or not set(cats) <= set(range(tr.shape[1]))
            or groups.dtype.kind not in "iu" or groups.shape != (design.x.shape[1],)
            or not np.array_equal(np.unique(groups), np.arange(tr.shape[1]))):
        raise ValueError("Invalid field grouping")
    for data, frame in ((design.x, tr), (design.test, te)):
        if (data.shape != (len(frame), len(groups)) or not np.isfinite(data).all()
                or frame.isna().any().any()):
            raise ValueError("Bad model matrix")
    for j in range(tr.shape[1]):
        if j in cats:
            encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            encoder.fit(tr.iloc[:, [j]])
        for data, frame in ((design.x, tr), (design.test, te)):
            field = frame.iloc[:, [j]]
            target = encoder.transform(field) if j in cats else field.to_numpy(dtype=float)
            if not np.array_equal(data[:, groups == j], target):
                raise ValueError("Native field does not reproduce its encoded block")
    return groups, cats


def _native_hash(train, y, test, yt, cats):
    features = [pd.util.hash_pandas_object(frame, index=False).to_numpy() for frame in (train, test)]
    return run.digest(*features, y, yt, np.asarray(cats, dtype=np.int64))


def prepare(task, seed, categorical):
    """One in-memory preparation per split. Never send source row IDs to workers."""
    from . import panel

    d = panel.load_design(task, seed)
    x, y, test, yt = d.x, d.y, d.test, d.yt
    groups, cats = _check_features(d)
    if bool(cats) != categorical:
        raise ValueError("Categorical task registry disagrees with the prepared data")
    rows = np.asarray(d.tr_rows), np.asarray(d.test_rows)
    for data, labels, ids in ((x, y, rows[0]), (test, yt, rows[1])):
        if (labels.shape != (len(data),) or not np.array_equal(np.unique(labels), [0, 1])
                or ids.shape != labels.shape or ids.dtype.kind not in "iu"
                or len(np.unique(ids)) != len(ids)):
            raise ValueError("Invalid split labels or row indices")
    if (np.intersect1d(*rows).size or np.intersect1d(
            run.data._profile_keys(x), run.data._profile_keys(test)).size):
        raise ValueError("Overlapping train and test rows or features")
    train, val = previous.split(x, y, seed)
    meta = dict(task=task, seed=seed, n_train=len(y), n_test=len(yt), features=x.shape[1],
                groups=d.native_train.shape[1], categorical=len(cats),
                data_hash=run.digest(x, y, test, yt), rows_hash=run.digest(*rows),
                groups_hash=run.digest(groups), split_hash=run.digest(train, val),
                native_hash=_native_hash(d.native_train, y, d.native_test, yt, cats))
    # Keep one design in memory as long as it is needed for job submission.
    numeric = (x, y, test, yt, train, val, groups, None)
    raw = (d.native_train, y, d.native_test, yt, train, val, groups, cats) if cats else None
    return meta, numeric, raw


def measure(name, inputs, meta, stamp):
    x, y, test, yt, tr, val, groups, cats = inputs
    seed = meta["seed"]
    start = time.process_time()
    model, details = fit(name, x, y, tr, val, seed, cat_features=cats)
    cpu = time.process_time() - start
    start = time.perf_counter()
    raw = np.asarray(model.decision_function(test), dtype=np.float64)
    predict = time.perf_counter() - start
    if raw.shape != (len(test),) or not np.isfinite(raw).all():
        raise ValueError("Invalid test logits")
    extra = {}
    if seed == SEEDS[0] and name in METHODS:
        from research.external101.run import collect

        extra["explain"] = collect(meta["task"], seed, name, model, x, y, test, groups)
    if (run.digest(tr, val) != meta["split_hash"] or run.digest(groups) != meta["groups_hash"]
            or (name == NATIVE and _native_hash(x, y, test, yt, cats) != meta["native_hash"])
            or (name != NATIVE and run.digest(x, y, test, yt) != meta["data_hash"])):
        raise ValueError("Worker input mismatch")
    return dict(**meta, model=name, protocol=stamp, cpu=cpu, predict=predict,
                raw_hash=run.digest(raw), **previous.metrics(raw, yt), **details, **extra)


def methods(task, protocol):
    return (*METHODS, NATIVE) if task in protocol["categorical_tasks"] else METHODS


def keys(protocol):
    return [(task, seed, m) for task in protocol["tasks"] for seed in SEEDS
            for m in methods(task, protocol)]


def validate(row, stamp):
    if (row["protocol"] != stamp or row["model"] not in (*METHODS, NATIVE)
            or row["seed"] not in SEEDS or not 1 <= row["groups"] <= row["features"]
            or not 0 <= row["categorical"] <= row["groups"]
            or min(row["n_train"], row["n_test"]) < 2):
        raise ValueError("Invalid run metadata")
    if not all(previous._hash_ok(row[k]) for k in (*IDENTITY, "curves_hash", "pred_hash", "raw_hash")):
        raise ValueError("Malformed hash")
    if row["model"] == "tail" and (not previous._hash_ok(row["tail_hash"])
                                   or not 0 <= row["gap"] < np.inf or row["iterations"] < 0):
        raise ValueError("Invalid tail diagnostics")
    if (len(row["rounds"]) != 6 or len(row["evaluated"]) != 6
            or not _probabilities(row["weights"], 6)
            or not all(type(n) is int and type(t) is int and 1 <= n <= t <= 768
                       for n, t in zip(row["rounds"], row["evaluated"]))):
        raise ValueError("Invalid path diagnostics")
    if (not all(0 <= row[k] < np.inf for k in ("cpu", "predict", "logloss"))
            or not all(0 <= row[k] <= 1 for k in ("auc", "brier"))):
        raise ValueError("Invalid timing or metric")
    need = row["seed"] == SEEDS[0] and row["model"] in METHODS
    if ("explain" in row) != need or (need and not isinstance(row["explain"], dict)):
        raise ValueError("Unexpected explanation coverage")
    if need:
        e = row["explain"]
        if (e["method"] != row["model"] or e["seed"] != row["seed"]
                or e["groups"] != row["groups"] or e["raw_hash"] != row["raw_hash"]
                or not previous._hash_ok(e["design_hash"])):
            raise ValueError("Inconsistent explanation")


def audit(rows, protocol, stamp):
    expected = set(keys(protocol))
    signatures = {}
    designs = {}
    for r in rows:
        key = r["task"], r["seed"], r["model"]
        if key not in expected:
            raise ValueError("Unexpected or duplicate result")
        expected.remove(key)
        validate(r, stamp)
        if bool(r["categorical"]) != (r["task"] in protocol["categorical_tasks"]):
            raise ValueError("Wrong category coverage")
        identity = tuple(r[k] for k in (*IDENTITY, *SHAPE))
        if signatures.setdefault(key[:2], identity) != identity:
            raise ValueError("Unpaired data, groups or inner split")
        if "explain" in r:
            design = r["explain"]["design_hash"]
            if designs.setdefault(key[:2], design) != design:
                raise ValueError("Unpaired explanation designs")
    if expected:
        raise ValueError(f"Missing {len(expected)} model runs")


def contrast(a, b, level):
    """Keep empty and singleton descriptive strata, with undefined intervals."""
    if len(a) >= 2:
        return previous.paired(a, b, level)
    delta = (a-b).mean()
    return dict(level=level, delta=delta, low=np.nan, high=np.nan, median=delta,
                wins=int(delta < -1e-12), losses=int(delta > 1e-12), ties=int(abs(delta) <= 1e-12))


def summarize(rows, protocol):
    cols = ("n_train", "n_test", "features", "groups", "categorical",
            "logloss", "brier", "auc", "cpu", "predict")
    scores = pd.DataFrame([dict(task=r["task"], model=r["model"], **{k: r[k] for k in cols})
                           for r in rows])
    groups = scores.groupby(["task", "model"])
    tasks = groups.mean().assign(splits=groups.size()).reset_index()
    primary = tasks.model != NATIVE
    tasks.loc[primary, "rank"] = tasks[primary].groupby("task").logloss.rank()
    means = tasks[primary].groupby("model")[["logloss", "auc", "brier", "cpu", "predict", "rank"]].mean()
    loss = tasks[primary].pivot(index="task", columns="model", values="logloss")
    small = tasks[tasks.model == "tail"].set_index("task").loc[loss.index].n_train <= SIZE
    effects, strata = [], []
    for name in METHODS[1:]:
        level = 1 - .05/(3 if name in run.BASELINES else 1)
        stats = previous.paired(loss["tail"], loss[name], level)
        effects.append(dict(model="tail", reference=name, tasks=len(loss),
                            family="libraries" if name in run.BASELINES else "internal",
                            upper_negative=stats["high"] < 0,
                            confirmed=stats["high"] < 0 and stats["loo_high"] < 0, **stats))
        for label, mask in (("small", small), ("large", ~small)):
            part = loss[mask]
            strata.append(dict(group=label, model="tail", reference=name, tasks=len(part),
                               tail_loss=part["tail"].mean(), reference_loss=part[name].mean(),
                               **contrast(part["tail"], part[name], .95)))
    external = all(r["confirmed"] for r in effects if r["family"] == "libraries")
    for r in effects:
        r["family_pass"] = external if r["family"] == "libraries" else r["confirmed"]
    cat = tasks[tasks.model == NATIVE].set_index("task")
    if set(cat.index) != set(protocol["categorical_tasks"]) or not (cat.splits == len(SEEDS)).all():
        raise ValueError("Incomplete native CatBoost coverage")
    native = []
    mixed = loss.catboost.copy()
    mixed.loc[cat.index] = cat.logloss
    for label, name, reference in (("categorical", "tail", cat.logloss),
                                   ("categorical", "catboost", cat.logloss),
                                   ("all", "tail", mixed)):
        left = loss.loc[reference.index, name]
        native.append(dict(group=label, model=name, reference=NATIVE if label == "categorical"
                           else "catboost_native_if_categorical", tasks=len(reference),
                           native_tasks=len(cat), native_fits=int(cat.splits.sum()),
                           model_loss=left.mean(), reference_loss=reference.mean(),
                           **contrast(left, reference, .95)))
    return dict(tasks=tasks, means=means.reset_index(), effects=pd.DataFrame(effects),
                strata=pd.DataFrame(strata), native=pd.DataFrame(native))


def report(rows, protocol, stamp, build):
    audit(rows, protocol, stamp)
    tables = summarize(rows, protocol)
    for name, table in tables.items():
        path = ROOT / (name + ".csv")
        blob = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if build:
            path.write_bytes(blob)
        elif path.read_bytes() != blob:
            raise ValueError(f"Recalculation mismatch for {name}")
    for name in ("means", "effects", "native"):
        print(tables[name].round(6).to_string(index=False))


def warm():
    from boostpaths.tail import TailBoost

    previous.warm()
    x = np.random.default_rng(7).normal(size=(100, 10))
    y = (x[:, 0] > 0).astype(np.int8)
    for cls in (CompactBoostSix, TailBoost):
        model = cls(random_state=7, n_estimators=5).fit(x, y)
        model.decision_function(x[:5])
        model.explain(x[:5], reference=x[6], groups=np.arange(x.shape[1]))


def jobs(protocol):
    """Generate expensive tasks first. Reuse an in-memory design across all its methods."""
    for task in sorted(protocol["tasks"], key=lambda t: -protocol["rows"][t]):
        has_native = task in protocol["categorical_tasks"]
        order = ("catboost", "tail", "compact_six", "xgboost", "lightgbm")
        if has_native:
            order = (NATIVE, *order)
        for seed in SEEDS:
            meta, numeric, native = prepare(task, seed, has_native)
            for name in order:
                yield (task, seed, name), (native if name == NATIVE else numeric), meta


def cache(key):
    return ROOT / (sha256(previous._json(key)).hexdigest()+".part")


def verify_replay(record, saved):
    if {**record, "cpu": None, "predict": None} != {**saved, "cpu": None, "predict": None}:
        raise ValueError(f"Replay mismatch for {record['task']} {record['seed']} {record['model']}")


def execute(protocol, stamp, workers, saved=None):
    """Bound queued designs. Persist only validated results, never source matrices."""
    replay = saved is not None
    prior = {(r["task"], r["seed"], r["model"]): r for r in saved} if replay else {}
    expected = keys(protocol)
    records, pending = {}, {}

    def finish():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            key = pending.pop(future)
            row = future.result()
            validate(row, stamp)
            if replay:
                verify_replay(row, prior[key])
            else:
                path = cache(key)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(previous._json(row))
                tmp.replace(path)
            records[key] = row
            if len(records) % 10 == 0 or len(records) == len(expected):
                print(f"{len(records)} / {len(expected)}", flush=True)

    warm()
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        for key, inputs, meta in jobs(protocol):
            if not replay and cache(key).exists():
                row = json.loads(cache(key).read_bytes())
                validate(row, stamp)
                if row["model"] != key[2] or any(row[k] != v for k, v in meta.items()):
                    raise ValueError("Stale cached result")
                records[key] = row
                continue
            while len(pending) >= workers + 5:
                finish()
            future = pool.submit(measure, key[2], inputs, meta, stamp)
            pending[future] = key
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
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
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
        archive.write_bytes(gzip.compress(b"".join(map(previous._json, rows)), mtime=0))
        manifest.write_bytes(previous._json(checksums()))
        for key in keys(protocol):
            cache(key).unlink()
    else:
        print(f"Exactly reproduced {len(rows)} fits and prediction digests, excluding timings.")


if __name__ == "__main__":
    main()
