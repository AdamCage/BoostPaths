"""Primary endpoints fixed before running experiment 001."""

import csv
from itertools import groupby

import numpy as np
from scipy.stats import spearmanr

from .instability import HEADER, METHODS, panels


def recall(target, scores):
    """Top decile retrieval. Stable descending order, row id breaks ties."""
    y = np.asarray(target, dtype=float)
    s = np.asarray(scores, dtype=float)
    if (y.ndim != 1 or y.shape != s.shape or len(y) < 10
            or not np.isfinite(y).all() or not np.isfinite(s).all()):
        raise ValueError("Invalid recall inputs")
    k = len(y) // 10
    expected = np.argsort(-y, kind="stable")[:k]
    predicted = np.argsort(-s, kind="stable")[:k]
    return len(np.intersect1d(expected, predicted)) / k


def evaluate(config, path):
    """Refuse partial, duplicated, reordered or malformed exports."""
    rows = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader)) != HEADER:
            raise ValueError("Unexpected columns")
        groups = groupby(reader, lambda r: (r[0], int(r[1]), int(r[2])))
        for expected, (key, records) in zip(panels(config), groups, strict=True):
            batch = list(records)
            if (key != expected or any(len(r) != len(HEADER) for r in batch)
                    or [int(r[3]) for r in batch] != list(range(config["queries"]))):
                raise ValueError(f"Incorrect panel {key}")
            y, *methods = np.asarray([r[4:] for r in batch], dtype=float).T
            if (y < 0).any():
                raise ValueError("Invalid standard deviation")
            for name, scores in zip(METHODS, methods, strict=True):
                corr = None
                if np.ptp(y) and np.ptp(scores):
                    corr = float(spearmanr(y, scores).statistic)
                rows.append(dict(world=key[0], n_train=key[1], replicate=key[2],
                                 method=name, recall=recall(y, scores), spearman=corr))
    return rows


def paired(differences, seed, resamples):
    """Rows are fixed strata. Columns are independent paired replicates."""
    diff = np.asarray(differences, float)
    if diff.ndim != 2 or diff.shape[1] < 2 or not np.isfinite(diff).all():
        raise ValueError("Expected complete paired panels")
    rng = np.random.default_rng(seed)
    draws = np.zeros(resamples)
    for cell in diff:
        draws += rng.choice(cell, size=(resamples, len(cell))).mean(axis=1)
    lo, hi = np.quantile(draws / len(diff), [.025, .975])
    return dict(mean=float(diff.mean()), low=float(lo), high=float(hi))


def summarize(config, rows):
    by_method = {}
    for name in METHODS:
        selected = [r for r in rows if r["method"] == name]
        if [(r["world"], r["n_train"], r["replicate"]) for r in selected] != panels(config):
            raise ValueError("A method is missing results")
        by_method[name] = np.asarray([r["recall"] for r in selected]).reshape(
            -1, config["replicates"])
    comparisons = {}
    for other in ("combined", "permuted", "score"):
        comparisons[other] = paired(by_method["full"] - by_method[other],
                                    config["seed"] + 1, config["bootstrap_resamples"])
    primary = comparisons["combined"]
    if primary["low"] > config["min_gain"] and comparisons["permuted"]["low"] > 0:
        verdict = "advance"
    elif primary["high"] < config["min_gain"]:
        verdict = "below_target"
    else:
        verdict = "inconclusive"
    return {"recall": {k: float(v.mean()) for k, v in by_method.items()},
            "full_minus": comparisons, "decision": verdict}
