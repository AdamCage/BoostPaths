"""Cost of unordered diagnostic features with and without SHAP."""

import argparse
from hashlib import sha256
from importlib import import_module, metadata
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from . import engines
from .features import _bag, _distance, _leaves, _ratio, _score
from .worlds import generate


def _values(algorithm, model, ids):
    """Look up individual leaf contributions without building any prefixes."""
    if algorithm == "catboost":
        counts = model.get_tree_leaf_counts().astype(np.int64)
        scale, _ = model.get_scale_and_bias()
        return scale * model.get_leaf_values()[ids + (counts.cumsum() - counts)]
    if algorithm == "xgboost":
        forest = json.loads(model.save_raw(raw_format="json"))["learner"]["gradient_booster"]
        # Terminal nodes retain their original node IDs and float32 outputs.
        lut = (np.asarray(tree["split_conditions"], dtype=np.float32)
               for tree in forest["model"]["trees"])
    elif algorithm == "lightgbm":
        lut = (engines._lgb_values(tree) for tree in model.dump_model()["tree_info"])
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return np.column_stack([a[i] for a, i in zip(lut, ids.T, strict=True)]).astype(float, copy=False)


def blocks(algorithm, model, X_train, X) -> dict[str, np.ndarray]:
    """Rebuild the four order-independent blocks from the model and numeric X."""
    train, query = np.asarray(X_train, dtype=float), np.asarray(X, dtype=float)
    if (train.ndim != 2 or query.ndim != 2 or train.shape[1] != query.shape[1]
            or not train.size or not query.size or not np.isfinite(train).all()
            or not np.isfinite(query).all()):
        raise ValueError("Expected finite non-empty numeric train and query matrices")
    train_leaf = engines._leaf(algorithm, model, train)
    ids = engines._leaf(algorithm, model, query)
    sizes = 1 + np.maximum(train_leaf.max(axis=0), ids.max(axis=0))
    return {
        "score": _score(engines.margin(algorithm, model, query)),
        "distance": _distance(train, query),
        "bag": _bag(_values(algorithm, model, ids)),
        "leaves": _leaves(train_leaf, ids, sizes),
    }


def _with_shap(algorithm, model, train, query):
    result = blocks(algorithm, model, train, query)
    values = np.abs(engines._shap(algorithm, model, query)[:, :-1])
    total = values.sum(axis=1)
    result["shap"] = np.column_stack((
        total, values.max(axis=1), values.mean(axis=1), values.std(axis=1),
        _ratio((values ** 2).sum(axis=1), total ** 2),
    ))
    return result


def _measure(algorithm, model, train, query, *, seed, warmups, repeats):
    jobs = {
        "raw": lambda: engines.margin(algorithm, model, query),
        "shap": lambda: engines._shap(algorithm, model, query),
        "lean": lambda: blocks(algorithm, model, train, query),
        "lean_shap": lambda: _with_shap(algorithm, model, train, query),
    }
    # Only the untimed reference call computes ordered and shuffled paths.
    reference = engines.blocks(algorithm, model, train, query, seed)
    errors = {}
    for method in ("lean", "lean_shap"):
        observed = jobs[method]()
        for key, values in observed.items():
            np.testing.assert_array_equal(values, reference[key], err_msg=f"{method}/{key}")
            errors[f"{method}/{key}"] = float(np.max(np.abs(values - reference[key])))

    times = {key: [] for key in jobs}
    schedule = []
    rng = np.random.default_rng(seed)
    for i in range(warmups + repeats):
        order = rng.permutation(list(jobs)).tolist()
        if i >= warmups:
            schedule.append(order)
        for key in order:
            fn = jobs[key]
            start = perf_counter_ns()
            fn()
            duration = (perf_counter_ns() - start) / 1e6
            if i >= warmups:
                times[key].append(duration)
    summary = {}
    for name, samples in times.items():
        q1, median, q3 = np.quantile(samples, [.25, .5, .75])
        summary[name] = dict(samples_ms=samples, median_ms=float(median), q1_ms=float(q1),
                             q3_ms=float(q3), iqr_ms=float(q3 - q1))
    return {"algorithm": algorithm, "rows": len(query), "methods": summary,
            "max_abs_error": errors, "round_order": schedule}


def benchmark():
    """Descriptive timings on fixed synthetic inputs for all three engines."""
    seed, warmups, repeats = 20261227, 2, 15
    train = generate("credit", 3000, seed, n_high=9)
    query = generate("credit", 250, seed + 1, segment="high")
    batches = []
    # Load optional native runtimes before threadpoolctl discovers thread pools.
    for algorithm in engines.ALGORITHMS:
        import_module(algorithm)
    with threadpool_limits(limits=1):
        for algorithm in engines.ALGORITHMS:
            model = engines.fit(algorithm, train.X, train.y, seed + 2, iterations=100)
            for n in (9, 250):
                batches.append(_measure(algorithm, model, train.X, query.X[:n], seed=seed + 3,
                                        warmups=warmups, repeats=repeats))
    libraries = (*engines.ALGORITHMS, "numpy", "scipy", "threadpoolctl")
    inputs = {"train": train.X, "labels": train.y, "queries": query.X}
    return {
        "world": "credit", "train_rows": len(train.X), "train_high": 9, "segment": "high",
        "seed": seed, "iterations": 100, "threads": 1, "warmups": warmups, "repeats": repeats,
        "python": platform.python_version(), "os": platform.platform(), "cpu": platform.processor(),
        "versions": {key: metadata.version(key) for key in libraries},
        "sha256": {key: sha256(value.tobytes()).hexdigest() for key, value in inputs.items()},
        "batches": batches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = benchmark()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
