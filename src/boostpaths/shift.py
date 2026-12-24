"""Transfer to synthetic, shifted credit requests. See protocol 006."""

import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import engines
from .metrics import recall
from .transfer import WIDTH, predict_external
from .worlds import generate, scenario


_METHODS = ("score", "distance", "shap", "bag", "order", "leaves", "base",
            "support", "full", "permuted")
_TARGETS = ("instability", "error", "mixed30", "seed_only", "rows_only")
_BLOCKS = {**WIDTH, "tail": 4}


def _panels(config):
    algs, levels = config["algorithms"], config["n_high"]
    if (config["queries"] < 10 or config["replicates"] < 1 or config["n_train"] < 9
            or config["refits"] < 4 or config["refits"] % 2
            or config["amounts"] != [25, 30, 35, 40, 45, 50]
            or 9 not in levels or len(set(levels)) != len(levels)
            or not algs or len(set(algs)) != len(algs) or not set(algs) <= set(engines.ALGORITHMS)):
        raise ValueError("Invalid shift design")
    return [(alg, rep, high) for alg in algs for rep in range(config["replicates"])
            for high in levels]


def _path(out, key):
    return out / "shift_panels" / ("-".join(map(str, key)) + ".npz")


def _inputs(config, key):
    # Neither algorithm nor n_high changes the underlying plan of a replicate.
    _, rep, high = key
    seq = np.random.SeedSequence([config["seed"], rep])
    data_seed, query_seed, model_seed, permutation_seed, resampling = seq.spawn(5)
    train = generate("credit", config["n_train"], int(data_seed.generate_state(1)[0]), n_high=high)
    query = generate("credit", config["queries"], int(query_seed.generate_state(1)[0]), segment="high")
    grid = [scenario(query, x) for x in config["amounts"]]
    return (train, query, grid, int(model_seed.generate_state(1)[0]),
            int(permutation_seed.generate_state(1)[0]), resampling)


def _identity(config, key, train, query):
    digest = hashlib.sha256(json.dumps([config, key], sort_keys=True).encode())
    for array in (train.X, train.y, query.X):
        digest.update(array.tobytes())
    return digest.hexdigest()


def _compute(config, key, path):
    algorithm, rep, high = key
    train, query, grid, fixed, permutation, resampling = _inputs(config, key)
    n = len(train.y)

    def fit(seed, rows=slice(None)):
        return engines.fit(algorithm, train.X[rows], train.y[rows], seed,
                           iterations=config["iterations"])

    def predict(model):
        return engines.margin(algorithm, model, query.X)

    reference = fit(fixed)
    blocks = engines.blocks(algorithm, reference, train.X, query.X, permutation)
    forecasts = predict_external(blocks, algorithm, rep)
    if set(forecasts) != set(_METHODS):
        raise ValueError("Incomplete external diagnostics")
    margins = engines.margin(algorithm, reference, np.vstack([s.X for s in grid]))
    arrays = {
        "identity": _identity(config, key, train, query),
        "raw": predict(reference),
        "grid": margins.reshape(len(grid), -1),
        **{"block_" + k: blocks[k] for k in _BLOCKS},
        **forecasts,
    }

    mixed, seed_only, rows_only = [], [], []
    for i, draw in enumerate(resampling.spawn(config["refits"])):
        sample_seed, model_seed = draw.spawn(2)
        rows = np.random.default_rng(sample_seed).integers(n, size=n)
        seed = int(model_seed.generate_state(1)[0])
        mixed.append(predict(fit(seed, rows)))
        if high == 9 and i < config["refits"] // 2:
            seed_only.append(predict(fit(seed)))
            rows_only.append(predict(fit(fixed, rows)))
    arrays["mixed"] = np.stack(mixed)
    if high == 9:
        arrays.update(seed_only=np.stack(seed_only), rows_only=np.stack(rows_only))
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file, **arrays)
    tmp.replace(path)
    return key


def _read(config, key, path, train, query):
    n, b = config["queries"], config["refits"]
    shapes = {"raw": (n,), "grid": (len(config["amounts"]), n), "mixed": (b, n)}
    shapes.update({k: (n,) for k in _METHODS})
    shapes.update({"block_" + k: (n, width) for k, width in _BLOCKS.items()})
    if key[2] == 9:
        shapes.update(seed_only=(b // 2, n), rows_only=(b // 2, n))
    with np.load(path, allow_pickle=False) as archive:
        required = {"identity", *shapes}
        if (set(archive.files) != required
                or archive["identity"].item() != _identity(config, key, train, query)):
            raise ValueError(f"Incorrect panel identity or fields for {key}")
        data = {k: archive[k] for k in required - {"identity"}}
    for name, array in data.items():
        if array.shape != shapes[name] or not np.isfinite(array).all():
            raise ValueError(f"Invalid panel array {key}, {name}")
        if name in _METHODS and np.any((array < 0) | (array > 1)):
            raise ValueError(f"Invalid rank scores for {key}, {name}")
    if not np.array_equal(data["block_score"][:, 0], data["raw"]):
        raise ValueError(f"Reference prediction mismatch in {key}")
    return data


def _check_recall(target, prediction):
    """Alternative top-k calculation with explicit row numbers as secondary key."""
    i = np.arange(len(target))
    k = len(target) // 10
    truth = set(np.lexsort((i, -target))[:k])
    ranking = np.lexsort((i, -prediction))[:k]
    return sum(idx in truth for idx in ranking) / k


def _summarize(config, key, path, checking):
    train, query, grid, *_ = _inputs(config, key)
    data = _read(config, key, path, train, query)
    p = np.stack([s.p for s in grid])
    q, q_high = expit(data["grid"]), expit(data["raw"])
    targets = {"instability": data["mixed"].std(axis=0, ddof=1),
               "error": np.abs(q_high - query.p)}
    if key[2] == 9:
        targets.update(mixed30=data["mixed"][:config["refits"] // 2].std(axis=0, ddof=1),
                       seed_only=data["seed_only"].std(axis=0, ddof=1),
                       rows_only=data["rows_only"].std(axis=0, ddof=1))
    keys = dict(zip(("algorithm", "replicate", "n_high"), key))
    metrics = []
    score = _check_recall if checking else recall
    for label, target in targets.items():
        values = {method: score(target, data[method]) for method in _METHODS}
        metrics.append({**keys, "target": label, **values,
                        "gain": values["support"] - values["base"]})
    gap = q[-1] - q[0]
    steps = np.diff(q, axis=0)
    inversions, plateaus = steps < -1e-12, np.abs(steps) <= 1e-12
    scenario_row = {
        **keys, "queries": len(q_high), "mae_high": targets["error"].mean(),
        "mae_gap": np.abs(gap - (p[-1] - p[0])).mean(),
        "reverse": int((gap < -1e-12).sum()), "flat": int((np.abs(gap) <= 1e-12).sum()),
        "reverse_any": int(inversions.any(axis=0).sum()), "flat_any": int(plateaus.any(axis=0).sum()),
        "inversions": int(inversions.sum()), "plateaus": int(plateaus.sum()),
    }
    columns = {"amount": query.amount, "p_high": query.p, "q_high": q_high}
    for amount, pi, qi in zip(config["amounts"], p, q, strict=True):
        columns[f"p{amount}"] = pi
        columns[f"q{amount}"] = qi
        scenario_row[f"mae{amount}"] = np.abs(pi - qi).mean()
    for name in _TARGETS:
        columns[name] = targets.get(name, [""] * len(q_high))
    columns.update({k: data[k] for k in _METHODS})
    rows = [{**keys, "row": i, **dict(zip(columns, values, strict=True))}
            for i, values in enumerate(zip(*columns.values(), strict=True))]
    return rows, metrics, scenario_row


def _table(path, rows, checking):
    if checking:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader, None) != list(rows[0]):
                raise ValueError(f"Incorrect header in {path}")
            for record, expected in zip(reader, rows, strict=True):
                if record != list(map(str, expected.values())):
                    raise ValueError(f"Result mismatch in {path} line {reader.line_num}")
    else:
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)


def _collect(config, out, *, checking):
    keys = _panels(config)
    if set((out / "shift_panels").glob("*.npz")) != {_path(out, k) for k in keys}:
        raise ValueError("Missing or unexpected shift panels")
    rows, metrics, scenarios = [], [], []
    for key in keys:
        batch, scores, scenario_row = _summarize(config, key, _path(out, key), checking)
        rows.extend(batch)
        metrics.extend(scores)
        scenarios.append(scenario_row)
    for label, table in (("rows", rows), ("metrics", metrics), ("scenarios", scenarios)):
        _table(out / f"shift_{label}.csv", table, checking)
    main = [m for m in metrics if m["n_high"] == 9 and m["target"] == "instability"]
    by_rep = [float(np.mean([m["gain"] for m in main if m["replicate"] == i]))
              for i in range(config["replicates"])]
    return {"panels": len(keys), "rows": len(rows), "gain": float(np.mean(by_rep)),
            "wins": sum(m["gain"] > 0 for m in main), "by_replicate": by_rep}


def run(config: dict, out: Path, jobs: int) -> dict:
    if jobs < 1:
        raise ValueError("Expected jobs >= 1")
    (out / "shift_panels").mkdir(parents=True, exist_ok=True)
    todo = [key for key in _panels(config) if not _path(out, key).exists()]
    if jobs == 1:
        for key in todo:
            _compute(config, key, _path(out, key))
    elif todo:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            jobs_submitted = [pool.submit(_compute, config, key, _path(out, key)) for key in todo]
            for i, job in enumerate(as_completed(jobs_submitted), 1):
                print(f"006 {i}/{len(todo)} finished {job.result()}", flush=True)
    return _collect(config, out, checking=False)


def verify(config: dict, out: Path) -> dict:
    """Reconstruct synthetic inputs and metrics from recorded panels, without fitting."""
    return _collect(config, out, checking=True)
