"""113. Replace the fourth of six CompactBoost paths on all three splits of 100."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.holdout100 import bench
from boostpaths.pathcontrast import path_weights
import numpy as np
import pandas as pd
from scipy.special import expit


OUT = Path("results/113")
SEEDS = (100011, 100012, 100013)
METHODS = ("geo_all", "geo_axis")
PRIOR = ("compact_six", *bench.run.BASELINES)
KEEP = (0, 1, 2, 4, 5)
STATS = ("logloss", "brier", "auc", "cpu", "predict", "weight4", "rounds4")
TABLES = ("fits", "tasks", "means", "effects", "strata", "checks")
FILES = ("protocol.json", "runs.jsonl", *(k+".csv" for k in TABLES))
encode = bench.previous._json
digest = bench.run.digest


def estimator(name, seed, length=768):
    from boostpaths.geometry_six import GeometryBoostSix

    if name not in METHODS:
        raise ValueError("Unexpected method")
    return GeometryBoostSix(families=name.removeprefix("geo_"), n_estimators=length,
                            patience=50, random_state=seed)


def signature(training):
    p, stamp = bench.locked(training)
    manifest = (bench.ROOT / "checksums.json").read_bytes()
    if (len(p["tasks"]) != 26 or list(SEEDS) != p["seeds"]
            or json.loads(manifest) != bench.checksums()):
        raise ValueError("Changed panel or reference archive")
    files = [Path(f"research/integrate113/{k}") for k in ("plan.md", "run.py")]
    files += [Path(f"src/boostpaths/{k}.py") for k in ("geometry", "geometry_kernel", "geometry_six")]
    return dict(tasks=p["tasks"], categorical_tasks=p["categorical_tasks"], seeds=list(SEEDS),
                parent=stamp, archive=sha256(manifest).hexdigest(), prior=list(PRIOR),
                settings={name: estimator(name, 0).get_params() for name in METHODS},
                files={k.as_posix(): bench.previous._source_hash(k) for k in files})


def reference(protocol):
    with gzip.open(bench.ROOT / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    bench.audit(rows, protocol, protocol["parent"])
    return {(r["task"], r["seed"], r["model"]): r for r in rows if r["model"] in PRIOR}


def freeze():
    if any((OUT / f).exists() for f in (*FILES, "checksums.json")) or any(OUT.glob("*.part")):
        raise FileExistsError("Keep the existing protocol and results")
    p = signature(True)
    reference(p)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "protocol.json").open("xb") as file:
        file.write(encode(p))
    print(f"Frozen {len(keys(p))} new fits.")


def locked(training):
    blob = (OUT / "protocol.json").read_bytes()
    p = json.loads(blob)
    if p != signature(training):
        raise ValueError("Protocol or sources changed")
    return p, sha256(blob).hexdigest()


def measure(name, inputs, meta, stamp):
    x, y, test, yt, tr, val, groups, _ = inputs
    start = time.process_time()
    model = estimator(name, meta["seed"]).fit(x, y, validation_indices=val)
    cpu = time.process_time()-start
    start = time.perf_counter()
    raw = np.asarray(model.decision_function(test), dtype=float)
    duration = time.perf_counter()-start
    if (raw.shape != yt.shape or not np.isfinite(raw).all()
            or meta["data_hash"] != digest(x, y, test, yt)
            or meta["split_hash"] != digest(tr, val) or meta["groups_hash"] != digest(groups)):
        raise ValueError("Bad predictions or changed inputs")
    curves = [np.asarray(c, dtype=float) for c in model.validation_curves_]
    rounds, weights = path_weights(curves, len(val))
    np.testing.assert_array_equal(rounds, model.rounds_)
    np.testing.assert_array_equal(weights, model.weights_)
    paths = model.estimators_
    if (len(paths) != 6 or (paths[3].depth, paths[3].learning_rate, paths[3].l2) != (3, .10, 1.)
            or paths[3].families != name.removeprefix("geo_")
            or any(int(m.n_estimators) != n for n, m in zip(rounds, paths, strict=True))):
        raise ValueError("Unexpected replacement path")
    direct = sum(w*p.decision_function(test) for w, p in zip(weights, paths, strict=True))
    np.testing.assert_allclose(raw, direct, atol=1e-10, rtol=0.)
    prob = model.predict_proba(test)
    np.testing.assert_allclose(prob, np.column_stack((expit(-raw), expit(raw))), atol=1e-12, rtol=0.)
    base, phi = model.explain(test[:8], reference=x[0], groups=groups)
    if phi.shape != (min(8, len(test)), meta["groups"]) or not np.isfinite(phi).all():
        raise ValueError("Bad grouped attributions")
    error = float(max(abs(base-model.decision_function(x[:1])[0]),
                      np.max(np.abs(base+phi.sum(axis=1)-raw[:8]))))
    return dict(**meta, model=name, protocol=stamp, cpu=cpu, predict=duration,
                raw_hash=digest(raw), **bench.previous.metrics(raw, yt),
                rounds=rounds.tolist(), weights=weights.tolist(), evaluated=list(map(len, curves)),
                curves_hash=digest(*curves), unchanged_hash=digest(*(curves[i] for i in KEEP)),
                error=error, checked=len(phi), phi_hash=digest(phi))


def validate(row, key, prior, stamp):
    if ((row["task"], row["seed"], row["model"]) != key or row["protocol"] != stamp
            or any(row[k] != prior[k] for k in (*bench.IDENTITY, *bench.SHAPE))
            or not all(bench.previous._hash_ok(row[k]) for k in
                       ("curves_hash", "unchanged_hash", "raw_hash", "pred_hash", "phi_hash"))
            or not all(0 <= row[k] < np.inf for k in ("cpu", "predict", "logloss"))
            or not all(0 <= row[k] <= 1 for k in ("auc", "brier"))
            or not 0 <= row["error"] <= 1e-8 or row["checked"] != min(8, row["n_test"])):
        raise ValueError(f"{key} invalid inputs, scores or explanations")
    if (not bench._probabilities(row["weights"], 6)
            or len(row["rounds"]) != 6 or len(row["evaluated"]) != 6
            or not all(1 <= n <= m <= 768 for n, m in zip(row["rounds"], row["evaluated"]))
            or any(row[k][i] != prior[k][i] for i in KEEP for k in ("rounds", "evaluated"))):
        raise ValueError(f"{key} mismatched six-path selection")


def keys(p):
    return [(task, seed, name) for task in p["tasks"] for seed in SEEDS for name in METHODS]


def audit(rows, p, ref, stamp):
    expected = set(keys(p))
    paired = {}
    for r in rows:
        key = r["task"], r["seed"], r["model"]
        if key not in expected:
            raise ValueError("Unexpected or duplicate fit")
        expected.remove(key)
        validate(r, key, ref[(*key[:2], PRIOR[0])], stamp)
        if paired.setdefault(key[:2], r["unchanged_hash"]) != r["unchanged_hash"]:
            raise ValueError("Changed validation curves outside fourth path")
    if expected:
        raise ValueError("Incomplete panel")


def summarize(rows, ref):
    # Explicit field order avoids dependence on JSON key ordering after a restart.
    cols = ("task", "seed", "model", "n_train", "n_test", "features", "groups", *STATS[:5])
    fits = pd.DataFrame([dict(**{k: r[k] for k in cols}, weight4=r["weights"][3],
                              rounds4=r["rounds"][3]) for r in [*rows, *ref.values()]])
    fits = fits.sort_values(["task", "seed", "model"])
    group = fits.groupby(["task", "model"])
    tasks = group[["n_train", "n_test", "features", "groups", *STATS]].mean()
    tasks = tasks.assign(splits=group.size()).reset_index()
    if not (tasks.splits == 3).all():
        raise ValueError("Missing or repeated splits")
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    tasks["group"] = np.where(tasks.n_train <= 2000, "small", "large")
    means, effects = [], []
    for label in ("all", "small", "large"):
        subset = tasks if label == "all" else tasks[tasks.group == label]
        scores = subset.groupby("model", as_index=False)[[*STATS, "rank"]].mean()
        scores.insert(0, "group", label)
        loss = subset.pivot(index="task", columns="model", values="logloss")
        scores.insert(2, "tasks", len(loss))
        means.append(scores)
        pairs = [(METHODS[0], other) for other in (METHODS[1], *PRIOR)] + [(METHODS[1], PRIOR[0])]
        for left, right in pairs:
            effects.append(dict(group=label, model=left, reference=right, tasks=len(loss),
                                **bench.contrast(loss[left], loss[right], 1-.05/6)))
    effects = pd.DataFrame(effects)
    checks = pd.DataFrame([dict(task=r["task"], seed=r["seed"], model=r["model"], error=r["error"],
                                checked=r["checked"], weight4=r["weights"][3],
                                prior_weight4=ref[r["task"], r["seed"], PRIOR[0]]["weights"][3],
                                rounds4=r["rounds"][3], evaluated4=r["evaluated"][3])
                           for r in rows]).sort_values(["task", "seed", "model"])
    return dict(fits=fits, tasks=tasks, means=pd.concat(means, ignore_index=True),
                effects=effects[effects.group == "all"], strata=effects[effects.group != "all"], checks=checks)


def report(rows, p, ref, stamp, build):
    audit(rows, p, ref, stamp)
    tables = summarize(rows, ref)
    for k, table in tables.items():
        path = OUT / (k+".csv")
        blob = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if build:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError(f"Different table {path}")
    for k in ("means", "effects"):
        print(tables[k].round(6).to_string(index=False))


def warm():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(256, 8))
    y = (x[:, 0]*x[:, 1]+x[:, 2] > 0).astype(np.int8)
    for name in METHODS:
        m = estimator(name, 7, 4).fit(x, y, validation_indices=np.arange(50))
        m.decision_function(x[:5])
        m.explain(x[:5], reference=x[0], groups=np.arange(8))


def cache(key):
    return OUT / (sha256(encode(key)).hexdigest()+".part")


def execute(p, ref, stamp, workers, saved=None):
    prior = {(r["task"], r["seed"], r["model"]): r for r in saved or []}
    results, pending = {}, {}

    def finish():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            key = pending.pop(future)
            row = future.result()
            validate(row, key, ref[(*key[:2], PRIOR[0])], stamp)
            if saved is not None:
                bench.verify_replay(row, prior[key])
            else:
                path = cache(key)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(encode(row))
                tmp.replace(path)
            results[key] = row
            if len(results) % 10 == 0:
                print(len(results), "/", len(keys(p)), flush=True)

    warm()
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        for task in sorted(p["tasks"], key=lambda t: -ref[t, SEEDS[0], PRIOR[0]]["n_train"]):
            for seed in SEEDS:
                inputs = None
                baseline = ref[task, seed, PRIOR[0]]
                for name in METHODS:
                    key = task, seed, name
                    if saved is None and cache(key).exists():
                        row = json.loads(cache(key).read_bytes())
                        validate(row, key, baseline, stamp)
                        results[key] = row
                        continue
                    while len(pending) >= workers+3:
                        finish()
                    if inputs is None:
                        meta, inputs, _ = bench.prepare(task, seed, task in p["categorical_tasks"])
                        if any(meta[k] != baseline[k] for k in (*bench.IDENTITY, *bench.SHAPE)):
                            raise ValueError("Unpaired task")
                    pending[pool.submit(measure, name, inputs, meta, stamp)] = key
        while pending:
            finish()
    return [results[key] for key in keys(p)]


def checksums():
    return {f: sha256((OUT / f).read_bytes()).hexdigest() for f in FILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for arg in ("freeze", "build", "replay"):
        mode.add_argument("--"+arg, action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    protocol, stamp = locked(args.build or args.replay)
    ref = reference(protocol)
    path = OUT / "runs.jsonl"
    manifest = OUT / "checksums.json"
    if args.build:
        if manifest.exists():
            raise FileExistsError("Use --replay to verify a completed run")
        saved = None
    else:
        if json.loads(manifest.read_bytes()) != checksums():
            raise ValueError("Changed results")
        saved = list(map(json.loads, path.read_bytes().splitlines()))
        report(saved, protocol, ref, stamp, False)
        if not args.replay:
            return
    actual = execute(protocol, ref, stamp, args.workers, saved)
    if locked(True) != (protocol, stamp):
        raise ValueError("Changed protocol during fitting")
    if args.build:
        report(actual, protocol, ref, stamp, True)
        path.write_bytes(b"".join(map(encode, actual)))
        manifest.write_bytes(encode(checksums()))
        for key in keys(protocol):
            cache(key).unlink()
    else:
        print(f"Exactly reproduced {len(actual)} new fits and explanations, excluding timings.")


if __name__ == "__main__":
    main()
