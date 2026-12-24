"""Descriptive single-thread timing study for the credit generator."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import catboost
import numpy as np
import scipy
from catboost import CatBoostClassifier, Pool
from threadpoolctl import threadpool_limits

from .features import build_features
from .paths import extract_path
from .worlds import generate


def _measure(model, train, query, seed, warmups, repeats):
    pool = Pool(query, thread_count=1)
    jobs = {
        "raw": lambda: model.predict(pool, prediction_type="RawFormulaVal", thread_count=1),
        "extract_path": lambda: extract_path(model, pool),
        "staged_predict": lambda: np.array(list(model.staged_predict(
            pool, prediction_type="RawFormulaVal", thread_count=1
        ))).T,
        "final_shap": lambda: model.get_feature_importance(
            pool, type="ShapValues", thread_count=1
        ),
        "build_features": lambda: build_features(model, train, query, seed=seed),
    }
    final = jobs["raw"]()
    path = jobs["extract_path"]().raw
    staged = jobs["staged_predict"]()
    shap_total = jobs["final_shap"]().sum(axis=1)
    checks = {
        "prefixes": (path, staged),
        "final": (path[:, -1], final),
        "shap_sum": (shap_total, final),
    }
    errors = {}
    for key, (actual, expected) in checks.items():
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, equal_nan=False)
        errors[key] = float(np.max(np.abs(actual - expected)))

    times = {key: [] for key in jobs}
    rng = np.random.default_rng(seed)
    for round_id in range(warmups + repeats):
        for key in rng.permutation(list(jobs)):
            fn = jobs[key]
            start = perf_counter_ns()
            fn()
            ms = (perf_counter_ns() - start) / 1e6
            if round_id >= warmups:
                times[key].append(ms)
    summary = {}
    for key, samples in times.items():
        q1, median, q3 = np.quantile(samples, [.25, .5, .75])
        summary[key] = dict(median_ms=float(median), q1_ms=float(q1), q3_ms=float(q3),
                            iqr_ms=float(q3-q1), samples_ms=samples)
    return {"rows": len(query), "max_abs_error": errors, "methods": summary}


def benchmark(config, *, sizes=(9, 400), warmups=2, repeats=15):
    """Train once and compare batches of high-amount held-out requests."""
    if repeats < 1 or warmups < 0 or not sizes or min(sizes) < 1:
        raise ValueError("Invalid benchmark sizes or repeat counts")
    n = max(config["sizes"])
    high = config["credit_high"]
    seed = int(config["seed"])
    train = generate("credit", n, seed, n_high=high)
    query = generate("credit", max(sizes), seed + 1, segment="high")
    with threadpool_limits(limits=1):
        model = CatBoostClassifier(
            **config["model"], random_seed=seed, thread_count=1,
            verbose=False, allow_writing_files=False,
        ).fit(train.X, train.y)
        batches = [_measure(model, train.X, query.X[:m], seed, warmups, repeats)
                   for m in sizes]
    return {
        "world": "credit", "train_rows": n, "train_high": high, "segment": "high",
        "seed": seed, "model": config["model"], "warmups": warmups, "repeats": repeats,
        "threads": 1, "python": platform.python_version(), "os": platform.platform(),
        "cpu": platform.processor(), "catboost": catboost.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "batches": batches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/001.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = benchmark(json.loads(args.config.read_text(encoding="utf-8")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
