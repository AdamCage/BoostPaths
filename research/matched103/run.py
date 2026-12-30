"""103. Transfer the prefix mixture alone to the six-path controls of 100."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.holdout100 import bench
from research.hybrid071 import baselines
from research.sparse072.controls import _Control
from boostpaths.tail import TailBoost, _trace_rows, factor_prefixes, solve_prefixes
from boostpaths.pathcontrast import path_weights
import numpy as np
import pandas as pd


ROOT = Path("results/103")
SEED = 100011
NAMES = bench.run.BASELINES
FILES = ("protocol.json", "runs.jsonl.gz", "tasks.csv", "means.csv", "effects.csv")
METRICS = ("logloss", "brier", "auc")
CHECK = ("rounds", "weights", "raw_hash", "pred_hash", *METRICS)
digest = bench.run.digest
dump = bench.previous._json


def signature(training):
    p, parent = bench.locked(training)
    if SEED != p["seeds"][0] or len(p["tasks"]) != 26:
        raise ValueError("Unexpected holdout panel")
    files = [Path("research/matched103") / f for f in ("run.py", "plan.md")]
    return dict(parent=parent, tasks=p["tasks"], rows=p["rows"], seed=SEED,
                categorical_tasks=p["categorical_tasks"], models=list(NAMES),
                files={f.as_posix(): bench.previous._source_hash(f) for f in files})


def freeze():
    if (any((ROOT / f).exists() for f in (*FILES, "checksums.json")) or any(ROOT.glob("*.part"))):
        raise FileExistsError("Keep the existing protocol and results")
    p = signature(True)
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "protocol.json").open("xb") as file:
        file.write(dump(p))
    print(f"Frozen {len(p['tasks'])} tasks on seed {SEED}.")


def locked(training):
    blob = (ROOT / "protocol.json").read_bytes()
    p = json.loads(blob)
    if p != signature(training):
        raise ValueError("Source or parent protocol changed")
    return p, sha256(blob).hexdigest()


def train(name, params, x, y, rounds, valid=None):
    """Keep trees past the best round. Record LightGBM rounds that added no tree."""
    if name != "lightgbm":
        if name == "catboost" and valid is not None:
            params = dict(params, use_best_model=False)
        model, curve = baselines._train(name, params, x, y, rounds, valid)
        return model, curve, None
    lgb = baselines.lgb
    data = lgb.Dataset(x, label=y)
    count, history = [], {}

    def observe(env):
        count.append(env.model.current_iteration())

    observe.order = 5
    callbacks = [observe]
    kwargs = {}
    if valid is not None:
        kwargs = dict(valid_sets=[lgb.Dataset(valid[0], label=valid[1], reference=data)],
                      valid_names=["val"])
        callbacks.extend([lgb.record_evaluation(history),
                          lgb.early_stopping(baselines.PATIENCE, verbose=False)])
    model = lgb.train(params, data, num_boost_round=rounds, callbacks=callbacks,
                      keep_training_booster=True, **kwargs)
    curve = history["val"]["binary_logloss"] if valid is not None else None
    return model, curve, count


def prefixes(name, model, count, x, length):
    """Yield every raw binary prefix in order. Never invert probabilities."""
    if name == "catboost":
        if model.tree_count_ != length:
            raise ValueError("Missing CatBoost trees")
        yield from model.staged_predict(x, prediction_type="RawFormulaVal",
                                        eval_period=1, thread_count=1)
    elif name == "xgboost":
        if model.num_boosted_rounds() != length:
            raise ValueError("Missing XGBoost trees")
        # A single cached DMatrix lets XGBoost reuse the previously computed sum.
        data = baselines.xgb.DMatrix(x, nthread=1)
        for end in range(1, length + 1):
            yield model.predict(data, output_margin=True, iteration_range=(0, end)).astype(float)
    elif name == "lightgbm":
        if len(count) != length or count[-1] != model.current_iteration():
            raise ValueError("Missing LightGBM rounds")
        raw = np.zeros(len(x))
        prev = 0
        for n in count:
            if n > prev:
                # LightGBM stores the initial binary intercept in the first tree.
                raw = raw + model.predict(x, raw_score=True, start_iteration=prev,
                                          num_iteration=n-prev, num_threads=1)
            yield raw
            prev = n
    else:
        raise ValueError("Unknown estimator")


def tune(name, settings, x, y, tr, val, default):
    """Return library losses on full validation and raw traces on the fixed subset."""
    curves, traces, errors = [], [], []
    keep = _trace_rows(len(val), default.large)
    a, b = x[tr], y[tr]
    vx, vy = x[val], y[val]
    for config in settings:
        m, curve, count = train(name, config, a, b, baselines.MAX_ROUNDS, (vx, vy))
        curve = np.asarray(curve, dtype=float)
        trace = np.empty((len(curve), len(vy[keep])))
        checked = []
        for i, raw in enumerate(prefixes(name, m, count, vx, len(curve))):
            trace[i] = raw[keep]
            checked.append(np.mean(np.logaddexp(0., raw)-vy*raw))
        if (len(checked) != len(curve) or not np.isfinite(checked).all()
                or not np.isfinite(curve).all()):
            raise ValueError("Invalid validation trace")
        # XGBoost evaluates log loss on rounded probabilities. Keep its original
        # curve for the marginal loss term even when logits have higher precision.
        errors.append(float(np.max(np.abs(curve-checked))))
        curves.append(curve)
        traces.append(trace)
        del m
    return curves, traces, vy[keep], errors


def fit(name, x, y, tr, val):
    """Obtain prefix weights, then independently refit the six selected lengths."""
    config = bench.configs(name, len(tr), SEED)
    default = TailBoost(random_state=SEED)
    curves, traces, labels, errors = tune(name, config, x, y, tr, val, default)
    lengths = list(map(len, curves))
    joint, gap, iterations = solve_prefixes(curves, traces, labels, default.blend,
                                          default.temperature, default.iterations, n_valid=len(val))
    weights, tails = factor_prefixes(joint, lengths, default.coverage)
    details = dict(curves_hash=digest(*curves), traces_hash=digest(*traces),
                   evaluated=lengths, trace_rows=len(labels), max_loss_error=errors,
                   weights=weights.tolist(), rounds=list(map(len, tails)), tail_hash=digest(*tails),
                   gap=float(gap), iterations=int(iterations))
    del traces
    paths = []
    for params, mass in zip(config, tails, strict=True):
        m, _, count = train(name, params, x, y, len(mass))
        paths.append((m, count))

    def predict(test):
        total = np.zeros(len(test))
        for w, mass, (model, count) in zip(weights, tails, paths, strict=True):
            scores = prefixes(name, model, count, test, len(mass))
            f = np.zeros(len(test))
            for p, raw in zip(mass, scores, strict=True):
                f += p*raw
            total += w*f
        return total

    return predict, details, curves


def original(name, x, y, test, tr, val, curves):
    """Recreate the ordinary control independently. Do not mix it into the predictor."""
    settings = bench.configs(name, len(tr), SEED)
    rounds, weights = path_weights(curves, len(val))
    fitted = tuple(baselines._train(name, params, x, y, int(n))[0]
                   for params, n in zip(settings, rounds, strict=True))
    raw = _Control(name, fitted, weights).decision_function(test)
    return raw, dict(rounds=rounds.tolist(), weights=weights.tolist())


def measure(name, inputs, meta, stamp):
    x, y, test, yt, tr, val, groups, _ = inputs
    start = time.process_time()
    predict, details, curves = fit(name, x, y, tr, val)
    cpu = time.process_time() - start
    start = time.perf_counter()
    raw = predict(test)
    elapsed = time.perf_counter() - start
    del predict
    old, check = original(name, x, y, test, tr, val, curves)
    if (not np.isfinite(raw).all() or not np.isfinite(old).all()
            or meta["data_hash"] != digest(x, y, test, yt)
            or meta["split_hash"] != digest(tr, val) or meta["groups_hash"] != digest(groups)):
        raise ValueError("Bad predictions or changed input")
    check.update(raw_hash=digest(old), **bench.previous.metrics(old, yt))
    return dict(**meta, protocol=stamp, model=name, cpu=cpu, predict=elapsed, original=check,
                raw_hash=digest(raw), **bench.previous.metrics(raw, yt), **details)


def validate(row, stamp):
    if (row["protocol"] != stamp or row["model"] not in NAMES or row["seed"] != SEED
            or not all(bench.previous._hash_ok(row[k]) for k in (
                *bench.IDENTITY, "curves_hash", "traces_hash", "tail_hash"))
            or not 1 <= row["trace_rows"] <= min(row["n_train"], 4096)
            or not 0 <= row["iterations"] <= TailBoost().iterations
            or not all(0 <= row[k] < np.inf for k in ("gap", "cpu", "predict"))
            or len(row["max_loss_error"]) != 6
            or not all(0 <= e < np.inf for e in row["max_loss_error"])):
        raise ValueError("Invalid metadata or traces")
    for d in (row, row["original"]):
        if (not all(bench.previous._hash_ok(d[k]) for k in ("pred_hash", "raw_hash"))
                or not 0 <= d["logloss"] < np.inf or not 0 <= d["brier"] <= 1
                or not 0 <= d["auc"] <= 1 or not bench._probabilities(d["weights"], 6)
                or len(d["rounds"]) != 6 or len(row["evaluated"]) != 6
                or not all(type(n) is int and type(t) is int and 1 <= n <= t <= 768
                           for n, t in zip(d["rounds"], row["evaluated"]))):
            raise ValueError("Invalid metrics or mixture")


def parent_archive(p):
    if json.loads((bench.ROOT / "checksums.json").read_bytes()) != bench.checksums():
        raise ValueError("Changed parent archive")
    with gzip.open(bench.ROOT / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    bench.audit(rows, p, p["parent"])
    return {(r["task"], r["model"]): r for r in rows if r["seed"] == SEED}


def keys(p):
    return [(task, name) for task in p["tasks"] for name in NAMES]


def audit(rows, p, stamp, archive):
    expected = set(keys(p))
    for r in rows:
        key = r["task"], r["model"]
        if key not in expected:
            raise ValueError("Unexpected or duplicate result")
        expected.remove(key)
        validate(r, stamp)
        previous = archive[key]
        for k in (*bench.IDENTITY, *bench.SHAPE, "curves_hash", "evaluated"):
            if r[k] != previous[k]:
                raise ValueError(f"{key} different inputs or validation curve in {k}")
        for k in CHECK:
            if r["original"][k] != previous[k]:
                raise ValueError(f"{key} ordinary control mismatch in {k}")
    if expected:
        raise ValueError("Incomplete paired results")


def summarize(rows, archive):
    columns = ("n_train", "n_test", "features", *METRICS, "cpu", "predict")
    records = [dict(task=t, model=m, **{c: r[c] for c in columns})
               for (t, m), r in archive.items() if m in (*NAMES, "tail")]
    records.extend(dict(task=r["task"], model=r["model"]+"_prefix",
                        **{c: r[c] for c in columns}) for r in rows)
    tasks = pd.DataFrame(records).sort_values(["task", "model"])
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    means = tasks.groupby("model", as_index=False)[[*METRICS, "cpu", "predict", "rank"]].mean()
    loss = tasks.pivot(index="task", columns="model", values="logloss")
    effects = []
    for name in NAMES:
        prefix = name+"_prefix"
        for model, ref in ((prefix, name), ("tail", prefix)):
            stats = bench.previous.paired(loss[model], loss[ref], 1-.05/6)
            effects.append(dict(model=model, reference=ref, tasks=len(loss), **stats))
    return dict(tasks=tasks, means=means, effects=pd.DataFrame(effects))


def report(rows, p, stamp, build):
    archive = parent_archive(p)
    audit(rows, p, stamp, archive)
    tables = summarize(rows, archive)
    for name, table in tables.items():
        path = ROOT / (name+".csv")
        blob = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if build:
            path.write_bytes(blob)
        elif path.read_bytes() != blob:
            raise ValueError(f"Recalculation mismatch for {name}")
    for name in ("means", "effects"):
        print(tables[name].round(6).to_string(index=False))
    for name in NAMES:
        worst = max(max(r["max_loss_error"]) for r in rows if r["model"] == name)
        print(f"{name} max absolute log-loss discrepancy from raw prefixes {worst:.6g}")


def cache(key):
    return ROOT / (sha256(dump(key)).hexdigest()+".part")


def execute(p, stamp, workers, saved=None):
    replay = saved is not None
    prior = {(r["task"], r["model"]): r for r in saved} if replay else {}
    results, pending = {}, {}

    def finish():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            key = pending.pop(future)
            r = future.result()
            validate(r, stamp)
            if replay:
                bench.verify_replay(r, prior[key])
            else:
                path = cache(key)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(dump(r))
                tmp.replace(path)
            results[key] = r
            if len(results) % 5 == 0:
                print(f"{len(results)} / {len(keys(p))}", flush=True)

    with ProcessPoolExecutor(workers) as pool:
        for task in sorted(p["tasks"], key=lambda t: -p["rows"][t]):
            meta, inputs, _ = bench.prepare(task, SEED, task in p["categorical_tasks"])
            for name in NAMES:
                key = task, name
                if not replay and cache(key).exists():
                    r = json.loads(cache(key).read_bytes())
                    validate(r, stamp)
                    if r["model"] != name or any(r[k] != v for k, v in meta.items()):
                        raise ValueError("Stale cached result")
                    results[key] = r
                    continue
                while len(pending) >= workers + 3:
                    finish()
                pending[pool.submit(measure, name, inputs, meta, stamp)] = key
        while pending:
            finish()
    return [results[k] for k in keys(p)]


def checksums():
    return {f: sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES} | {
        "parent": sha256((bench.ROOT / "checksums.json").read_bytes()).hexdigest()}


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
    p, stamp = locked(args.build or args.replay)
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
        report(saved, p, stamp, False)
        if not args.replay:
            return
    rows = execute(p, stamp, args.workers, saved)
    if locked(True) != (p, stamp):
        raise ValueError("Protocol changed during the run")
    if args.build:
        if not (bench.ROOT / "checksums.json").exists():
            print("All parts saved. Repeat --build after experiment 100 finishes.")
            return
        report(rows, p, stamp, True)
        archive.write_bytes(gzip.compress(b"".join(map(dump, rows)), mtime=0))
        manifest.write_bytes(dump(checksums()))
        for key in keys(p):
            cache(key).unlink()
    else:
        print(f"Exactly reproduced {len(rows)} prefix mixtures and ordinary controls, excluding timings.")


if __name__ == "__main__":
    main()
