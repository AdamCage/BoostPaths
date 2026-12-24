"""Exploratory paired retraining diagnostics on the pinned UCI table."""

import csv
import hashlib
import io
from pathlib import Path

from catboost import CatBoostClassifier, Pool
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .features import build_features
from .instability import METHODS, _margin, _seed
from .metrics import recall


_METHODS = {
    "score": METHODS["score"],
    "distance": ("score", "distance"),
    "leaves": METHODS["leaves"],
    "bag": METHODS["bag"],
    "order": METHODS["order"],
    "shap": ("score", "shap"),
    "combined": METHODS["combined"],
    "full": METHODS["full"],
}

# All nominal levels from the UCI codebook, including unobserved codes.
_NOMINAL = {
    "laufkont": range(1, 5), "moral": range(5), "verw": range(11),
    "sparkont": range(1, 6), "famges": range(1, 5), "buerge": range(1, 4),
    "weitkred": range(1, 4), "wohn": range(1, 4),
}


def _load(config):
    raw = Path(config["data"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != config["sha256"]:
        raise ValueError("Unexpected South German Credit SHA-256")
    names = raw.splitlines()[0].decode("ascii").split()
    table = np.loadtxt(io.BytesIO(raw), dtype=int, skiprows=1)
    if names[-1] != "kredit" or table.shape != (1000, 21):
        raise ValueError("Unexpected South German Credit schema")
    _, first = np.unique(table[:, :-1], return_index=True, axis=0)
    ids = np.sort(first)
    data = table[ids]
    columns = []
    for name, x in zip(names[:-1], data[:, :-1].T, strict=True):
        if name in _NOMINAL:
            indicators = x[:, None] == np.array(_NOMINAL[name])
            if not indicators.any(axis=1).all():
                raise ValueError(f"Unknown code in {name}")
            columns.append(indicators)
        else:
            columns.append(x)
    return np.column_stack(columns).astype(float), 1 - data[:, -1], ids


def _split(n, train, queries, sequence):
    if train < 2 or queries < 10 or 2 * (train + queries) > n:
        raise ValueError("Invalid sizes for disjoint training and query panels")
    idx = np.random.default_rng(sequence).permutation(n)
    parts = np.split(idx, [train, train + queries, 2 * train + queries, 2 * (train + queries)])
    return parts[:4]


def _problem(config, X, y, train, query, sequence):
    fit, perm, resampling = sequence.spawn(3)

    def model(rows, seed):
        return CatBoostClassifier(
            **config["model"], random_seed=_seed(seed), thread_count=1,
            verbose=False, allow_writing_files=False,
        ).fit(X[rows], y[rows])

    reference = model(train, fit)
    blocks = build_features(reference, X[train], X[query], seed=_seed(perm))
    shap = reference.get_feature_importance(
        Pool(X[query], thread_count=1), type="ShapValues", thread_count=1,
    )
    np.testing.assert_allclose(shap.sum(axis=1), blocks["score"][:, 0], atol=1e-10, rtol=0)
    blocks["shap"] = shap[:, :-1]

    draws = []
    for attempt in resampling.spawn(config["refits"]):
        sample_seed, model_seed = attempt.spawn(2)
        rows = np.random.default_rng(sample_seed).choice(train, size=len(train), replace=True)
        draws.append(_margin(model(rows, model_seed), X[query]))
    return blocks, np.std(draws, axis=0, ddof=1)


def _forecasts(config, a, target, b, seed):
    predictions = {}
    for name, keys in _METHODS.items():
        reg = ExtraTreesRegressor(**config["regressor"], n_jobs=1, random_state=seed)
        reg.fit(np.column_stack([a[k] for k in keys]), target)
        predictions[name] = reg.predict(np.column_stack([b[k] for k in keys]))
    return predictions


def run(config: dict, out: Path) -> dict:
    """Keep splits paired. Means describe this one table, not independent samples."""
    if config["replicates"] < 1 or config["refits"] < 2:
        raise ValueError("Expected at least one split and two refits")
    X, y, source = _load(config)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    sequences = np.random.SeedSequence(config["seed"]).spawn(config["replicates"])
    with (out / "public_rows.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["replicate", "row", "source_row", "instability", *_METHODS])
        for rep, sequence in enumerate(sequences):
            split, development, evaluation, meta = sequence.spawn(4)
            train_a, query_a, train_b, query_b = _split(
                len(X), config["n_train"], config["queries"], split
            )
            a, target_a = _problem(config, X, y, train_a, query_a, development)
            b, target_b = _problem(config, X, y, train_b, query_b, evaluation)
            forecasts = _forecasts(config, a, target_a, b, _seed(meta))
            scores = {m: recall(target_b, predictions) for m, predictions in forecasts.items()}
            results.append({"replicate": rep, **scores, "gain": scores["leaves"] - scores["distance"]})
            for i, row in enumerate(zip(source[query_b], target_b, *forecasts.values(), strict=True)):
                writer.writerow([rep, i, *row])

    with (out / "public_replicates.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    return {
        "rows": len(results) * config["queries"], "replicates": len(results),
        "recall": {m: float(np.mean([row[m] for row in results])) for m in _METHODS},
        "gain": float(np.mean([row["gain"] for row in results])),
        "wins": sum(row["gain"] > 0 for row in results),
    }
