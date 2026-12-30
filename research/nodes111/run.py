"""111. Compare split families within depth-three trees on the first 100 split."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

from research.holdout100 import bench
from research.compact087.run import oracle
from boostpaths.compact import CompactPath
import numpy as np
import pandas as pd


OUT = Path("results/111")
SEED = 100011
DEPTH, LIMIT, PATIENCE = 3, 160, 24
GEO = ("geo_all", "geo_axis", "geo_terminal")
METHODS = (*GEO, "compact_tree", "compact_hybrid")
PRIOR = ("compact_six", *bench.run.BASELINES)
FAMILIES = ("axis", "projection", "radial", "product", "xor")
METRICS = ("logloss", "brier", "auc")
TIMES = ("cpu", "predict", "explain_cpu")
TABLES = ("tasks", "means", "effects", "nodes", "usage", "explanations")
FILES = ("protocol.json", "runs.jsonl", *(k+".csv" for k in TABLES))
encode = bench.previous._json
digest = bench.run.digest


def estimator(name, seed, length=LIMIT):
    if name in GEO:
        from boostpaths.geometry import GeometryBoost

        return GeometryBoost(random_state=seed, n_estimators=length, depth=DEPTH,
                             patience=PATIENCE, families="axis" if name == "geo_axis" else "all",
                             terminal=name == "geo_terminal")
    if name not in METHODS:
        raise ValueError("Unknown estimator")
    return CompactPath(random_state=seed, n_estimators=length, depth=DEPTH, learning_rate=.10,
                       l2=3., max_bins=64, hybrid=name == "compact_hybrid")


def signature(training):
    p, stamp = bench.locked(training)
    if len(p["tasks"]) != 26 or SEED != p["seeds"][0]:
        raise ValueError("Unexpected panel")
    manifest = (bench.ROOT / "checksums.json").read_bytes()
    if json.loads(manifest) != bench.checksums():
        raise ValueError("Changed reference archive")
    files = [Path(f"research/nodes111/{k}") for k in ("plan.md", "run.py")]
    files += [Path(f"src/boostpaths/{k}.py") for k in ("geometry", "geometry_kernel")]
    return dict(tasks=p["tasks"], categorical_tasks=p["categorical_tasks"],
                seed=SEED, parent=stamp, archive=sha256(manifest).hexdigest(),
                settings={name: estimator(name, SEED).get_params() for name in METHODS},
                prior=list(PRIOR), files={k.as_posix(): bench.previous._source_hash(k) for k in files})


def reference(protocol):
    with gzip.open(bench.ROOT / "runs.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    bench.audit(rows, protocol, protocol["parent"])
    return {(r["task"], r["model"]): r for r in rows if r["seed"] == SEED and r["model"] in PRIOR}


def freeze():
    if (any((OUT / f).exists() for f in (*FILES, "checksums.json")) or any(OUT.glob("*.part"))):
        raise FileExistsError("Keep the existing protocol and results")
    protocol = signature(True)
    reference(protocol)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "protocol.json").open("xb") as file:
        file.write(encode(protocol))
    print(f"Frozen {len(protocol['tasks'])} tasks and {len(METHODS)} new methods.")


def locked(training):
    blob = (OUT / "protocol.json").read_bytes()
    protocol = json.loads(blob)
    if protocol != signature(training):
        raise ValueError("Changed sources or reference protocol")
    return protocol, sha256(blob).hexdigest()


def fit(name, x, y, tr, val):
    if not np.array_equal(tr, np.setdiff1d(np.arange(len(y)), val)):
        raise ValueError("Expected common validation split")
    model = estimator(name, SEED)
    if name in GEO:
        model.fit(x, y, validation_indices=val)
        curve = np.asarray(model.validation_loss_, dtype=float)
        rounds = int(model.rounds_)
        if rounds != len(model.estimators_):
            raise ValueError("Unexpected number of refitted trees")
    else:
        model.fit(x[tr], y[tr], eval_set=(x[val], y[val]), patience=PATIENCE)
        curve = np.asarray(model.validation_loss_, dtype=float)
        rounds = int(curve.argmin())+1
        model = estimator(name, SEED, rounds).fit(x, y)
        if rounds != len(model.steps_):
            raise ValueError("Unexpected compact path length")
    if (curve.ndim != 1 or not 1 <= len(curve) <= LIMIT or not np.isfinite(curve).all()
            or rounds != int(curve.argmin())+1):
        raise ValueError("Invalid validation history or selected length")
    return model, dict(rounds=rounds, evaluated=len(curve), best_loss=float(curve.min()),
                       curve_hash=digest(curve))


def node_stats(model, name, groups):
    """Count reached internal heap positions only, keeping one row per family and depth."""
    slots = (1 << DEPTH)-1
    codes = np.zeros((len(model.estimators_), slots), dtype=np.int64)
    arity = np.zeros_like(codes)
    fields = np.zeros_like(codes)
    for i, tree in enumerate(model.estimators_):
        kind = np.asarray(tree.kind)
        if (kind.ndim != 1 or kind.dtype.kind not in "iu" or not len(kind)
                or np.any(kind < 0) or np.any(kind > len(FAMILIES)) or np.any(kind[slots:])):
            raise ValueError("Invalid split code or depth")
        codes[i, :min(slots, len(kind))] = kind[:slots]
        for j in np.flatnonzero(codes[i]):
            width = int(tree.arity[j])
            cols = tree.columns[j, :width]
            if (not 1 <= width <= 4 or len(np.unique(cols)) != width or np.any(cols < 0)
                    or np.any(cols >= len(groups)) or (width == 1) != (codes[i, j] == 1)):
                raise ValueError("Invalid node support")
            arity[i, j] = width
            fields[i, j] = len(np.unique(groups[cols]))
    children = np.zeros_like(codes, dtype=bool)
    for j in range(1, slots):
        children[:, (j-1)//2] |= codes[:, j] > 0
    if (np.any(children & (codes == 0)) or (name == "geo_axis" and np.any(codes > 1))
            or (name == "geo_terminal" and np.any(children & (codes > 1)))):
        raise ValueError("Incompatible heap for split family")
    levels = []
    for d in range(DEPTH):
        block = slice((1 << d)-1, (2 << d)-1)
        for k, family in enumerate(FAMILIES, 1):
            selected = codes[:, block] == k
            levels.append(dict(depth=d, family=family, nodes=int(selected.sum()),
                               terminal=int((selected & ~children[:, block]).sum()),
                               trees=int(selected.any(axis=1).sum()),
                               multi_field=int((selected & (fields[:, block] > 1)).sum()),
                               **{f"arity{j}": int((selected & (arity[:, block] == j)).sum())
                                  for j in range(1, 5)}))
    return dict(levels=levels, nodes=int((codes > 0).sum()), multivariate=int((codes > 1).sum()),
                multivariate_trees=int((codes > 1).any(axis=1).sum()), kind_hash=digest(codes))


def explanations(model, sample, ref, groups, raw):
    start = time.process_time()
    base, phi = model.explain(sample, reference=ref, groups=groups)
    cpu = time.process_time()-start
    if phi.shape != (len(sample), int(groups.max())+1) or not np.isfinite(phi).all():
        raise ValueError("Invalid grouped attribution")
    error = float(max(abs(model.decision_function(ref[None])[0]-base),
                      np.max(np.abs(raw-base-phi.sum(axis=1)))))
    if not 0 <= error <= 1e-8:
        raise ValueError("Reference decomposition failed")
    ordered = np.sort(np.abs(phi), axis=1)[:, ::-1]
    mass = ordered.sum(axis=1)
    n = np.argmax(np.cumsum(ordered, axis=1) >= .9*mass[:, None], axis=1)+1
    n[mass <= 1e-10] = phi.shape[1]
    result = dict(checked=len(sample), error=error, zero=int((mass <= 1e-10).sum()),
                  fraction90=float(n.mean()/phi.shape[1]), phi_hash=digest(phi))
    for unit, ids in (("fields", groups), ("merged", groups % 6)):
        trial = oracle(model, sample[0], ref, ids)
        result[unit+"_changed"] = int(trial["changed"])
        if "exact" in trial:
            gap = np.abs(np.asarray(trial["estimate"])-trial["exact"])
            result[unit+"_error"] = float(gap.max())
    return result, cpu


def measure(name, inputs, meta, stamp):
    x, y, test, yt, tr, val, groups, _ = inputs
    start = time.process_time()
    model, details = fit(name, x, y, tr, val)
    cpu = time.process_time()-start
    start = time.perf_counter()
    raw = np.asarray(model.decision_function(test), dtype=float)
    duration = time.perf_counter()-start
    if (raw.shape != yt.shape or not np.isfinite(raw).all()
            or meta["data_hash"] != digest(x, y, test, yt)
            or meta["split_hash"] != digest(tr, val) or meta["groups_hash"] != digest(groups)):
        raise ValueError("Invalid predictions or changed input")
    info, elapsed = explanations(model, test[:32], x[0], groups, raw[:32])
    if name in GEO:
        details["structure"] = node_stats(model, name, groups)
    else:
        details.update(searches=sum(int(s.searched) for s in model.steps_),
                       corrections=sum(s.challenger is not None for s in model.steps_))
    return dict(**meta, model=name, protocol=stamp, cpu=cpu, predict=duration, explain_cpu=elapsed,
                raw_hash=digest(raw), **bench.previous.metrics(raw, yt), explain=info, **details)


def validate_nodes(row):
    info = row["structure"]
    levels = info["levels"]
    expected = [(d, k) for d in range(DEPTH) for k in FAMILIES]
    if ([(r["depth"], r["family"]) for r in levels] != expected
            or not bench.previous._hash_ok(info["kind_hash"])
            or sum(r["nodes"] for r in levels) != info["nodes"]
            or sum(r["nodes"] for r in levels if r["family"] != "axis") != info["multivariate"]
            or not 0 <= info["multivariate_trees"] <= min(row["rounds"], info["multivariate"])
            or (row["model"] == "geo_axis" and info["multivariate"])):
        raise ValueError("Invalid node summary")
    for d in range(DEPTH):
        layer = [r for r in levels if r["depth"] == d]
        if sum(r["nodes"] for r in layer) > row["rounds"]*(1 << d):
            raise ValueError("More nodes than available positions")
        for r in layer:
            if (not 0 <= r["terminal"] <= r["nodes"]
                    or not 0 <= r["multi_field"] <= r["nodes"]
                    or sum(r[f"arity{j}"] for j in range(1, 5)) != r["nodes"]
                    or (r["family"] == "axis" and (r["multi_field"] or r["arity1"] != r["nodes"]))
                    or not 0 <= r["trees"] <= min(row["rounds"], r["nodes"])
                    or r["nodes"] > r["trees"]*(1 << d)
                    or ((d == DEPTH-1 or (row["model"] == "geo_terminal" and r["family"] != "axis"))
                        and r["terminal"] != r["nodes"])):
                raise ValueError("Inconsistent terminal or tree count")


def validate(row, key, prior, stamp):
    if ((row["task"], row["model"]) != key or row["seed"] != SEED or row["protocol"] != stamp
            or any(row[k] != prior[k] for k in (*bench.IDENTITY, *bench.SHAPE))
            or not 1 <= row["rounds"] <= row["evaluated"] <= LIMIT
            or not all(bench.previous._hash_ok(row[k]) for k in ("curve_hash", "raw_hash", "pred_hash"))
            or not all(0 <= row[k] < np.inf for k in (*TIMES, "logloss", "best_loss"))
            or not all(0 <= row[k] <= 1 for k in ("auc", "brier"))):
        raise ValueError(f"{key} input, metric or fit mismatch")
    info = row["explain"]
    if (not bench.previous._hash_ok(info["phi_hash"]) or info["checked"] != min(32, row["n_test"])
            or not 0 <= info["error"] <= 1e-8 or not 0 <= info["zero"] <= info["checked"]
            or not 0 < info["fraction90"] <= 1):
        raise ValueError("Invalid explanation diagnostics")
    for unit, cap in (("fields", row["groups"]), ("merged", min(6, row["groups"]))):
        count = info[unit+"_changed"]
        if (not 0 <= count <= cap or (unit+"_error" in info) != (count <= 10)
                or not 0 <= info.get(unit+"_error", 0.) <= 1e-8):
            raise ValueError("Missing or inaccurate full-game check")
    if row["model"] in GEO:
        validate_nodes(row)
    elif (not 0 <= row["corrections"] <= row["searches"] <= row["rounds"]
          or (row["model"] == "compact_tree" and row["searches"])):
        raise ValueError("Invalid compact path")


def keys(p):
    return [(task, name) for task in p["tasks"] for name in METHODS]


def audit(rows, p, ref, stamp):
    expected = set(keys(p))
    for row in rows:
        key = row["task"], row["model"]
        if key not in expected:
            raise ValueError("Unexpected or duplicate result")
        expected.remove(key)
        validate(row, key, ref[row["task"], PRIOR[0]], stamp)
    if expected:
        raise ValueError("Incomplete paired results")


def summarize(rows, ref):
    general = ("task", "model", "n_train", "n_test", "features", "groups", *METRICS, "cpu", "predict")
    tasks, nodes, explanations = [], [], []
    for r in rows:
        head = dict(task=r["task"], model=r["model"])
        rec = dict(paths=1, **{k: r[k] for k in (*general, "rounds", "evaluated", "best_loss")})
        if r["model"] in GEO:
            stats = r["structure"]
            rec.update({k: stats[k] for k in ("nodes", "multivariate", "multivariate_trees")})
            nodes.extend(dict(**head, rounds=r["rounds"], **level) for level in stats["levels"])
        else:
            rec.update(searches=r["searches"], corrections=r["corrections"])
        tasks.append(rec)
        explanations.append(dict(**head, cpu=r["explain_cpu"], **r["explain"]))
    tasks.extend(dict(paths=6, **{k: r[k] for k in general}) for r in ref.values())
    frame = pd.DataFrame(tasks).sort_values(["task", "model"])
    new = frame.paths == 1
    frame.loc[new, "rank"] = frame[new].groupby("task").logloss.rank()
    means = frame.groupby(["model", "paths"], as_index=False)[[*METRICS, "cpu", "predict", "rank",
                                                                 "rounds", "evaluated"]].mean()
    loss = frame.pivot(index="task", columns="model", values="logloss")
    effects = []
    for name in (*METHODS[1:], *PRIOR):
        effects.append(dict(model=GEO[0], reference=name, tasks=len(loss),
                            family="single" if name in METHODS else "archive",
                            **bench.previous.paired(loss[GEO[0]], loss[name], 1-.05/4)))
    nodes = pd.DataFrame(nodes)
    usage = nodes.groupby(["model", "depth", "family"], as_index=False)[
        ["nodes", "terminal", "trees", "rounds", "multi_field", "arity1", "arity2", "arity3", "arity4"]].sum()
    total = usage.groupby(["model", "depth"]).nodes.transform("sum")
    usage["share_at_depth"] = usage.nodes/total.replace(0, np.nan)
    usage["tree_fraction"] = usage.trees/usage.rounds
    return dict(tasks=frame, means=means, effects=pd.DataFrame(effects),
                nodes=nodes, usage=usage, explanations=pd.DataFrame(explanations))


def report(rows, p, ref, stamp, build):
    audit(rows, p, ref, stamp)
    result = summarize(rows, ref)
    for name, table in result.items():
        blob = table.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        path = OUT / (name+".csv")
        if build:
            path.write_bytes(blob)
        elif path.read_bytes() != blob:
            raise ValueError(f"Different table {path}")
    for name in ("means", "effects"):
        print(result[name].round(6).to_string(index=False))


def warm():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(256, 8))
    y = (x[:, 0]*x[:, 1]+x[:, 2] > 0).astype(np.int8)
    for name in METHODS:
        model = estimator(name, 7, 4)
        if name in GEO:
            model.fit(x, y, validation_indices=np.arange(50))
        else:
            model.fit(x, y)
        model.decision_function(x[:5])
        model.explain(x[:5], reference=x[0], groups=np.arange(8))


def cache(key):
    return OUT / (sha256(encode(key)).hexdigest()+".part")


def execute(p, ref, stamp, workers, saved=None):
    prior = {(r["task"], r["model"]): r for r in saved or []}
    pending, results = {}, {}

    def finish():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            key = pending.pop(future)
            row = future.result()
            validate(row, key, ref[key[0], PRIOR[0]], stamp)
            if saved is not None:
                if ({k: v for k, v in row.items() if k not in TIMES}
                        != {k: v for k, v in prior[key].items() if k not in TIMES}):
                    raise ValueError(f"Replay mismatch for {key}")
            else:
                path = cache(key)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(encode(row))
                tmp.replace(path)
            results[key] = row
            if len(results) % 10 == 0:
                print(len(results), "/", len(keys(p)), flush=True)

    def size(task):
        r = ref[task, PRIOR[0]]
        return r["n_train"]*r["features"]

    warm()
    with ProcessPoolExecutor(workers, initializer=warm) as pool:
        for task in sorted(p["tasks"], key=size, reverse=True):
            meta, inputs, _ = bench.prepare(task, SEED, task in p["categorical_tasks"])
            if any(meta[k] != ref[task, PRIOR[0]][k] for k in (*bench.IDENTITY, *bench.SHAPE)):
                raise ValueError("Unpaired task")
            for name in METHODS:
                key = task, name
                if saved is None and cache(key).exists():
                    row = json.loads(cache(key).read_bytes())
                    validate(row, key, ref[task, PRIOR[0]], stamp)
                    results[key] = row
                    continue
                while len(pending) >= workers + 3:
                    finish()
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
