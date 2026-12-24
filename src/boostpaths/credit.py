"""Paired synthetic credit response experiment, research/protocols/002.md."""

import csv
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor

from .paths import extract_path
from .worlds import generate, scenario


def _contrast(v):
    """Order-independent differences in logit space, including exact inactivity."""
    magnitude = np.abs(v)
    mass = magnitude.sum(axis=1)
    top = np.divide(magnitude.max(axis=1), mass, out=np.zeros_like(mass), where=mass > 0)
    return {
        "active": np.count_nonzero(v, axis=1),
        "mass": mass,
        "top_share": top,
        "cancellation": np.maximum(mass - np.abs(v.sum(axis=1)), 0),
    }


def _shape(v, endpoint):
    path = v.cumsum(axis=1)
    path[:, -1] = endpoint
    t = v.shape[1]
    reference = endpoint[:, None] * (np.arange(1, t + 1) / t)
    return np.column_stack((
        path.mean(axis=1),
        np.abs(path - reference).max(axis=1),
        np.abs(v[:, 3*t//4:]).sum(axis=1),
        (path * endpoint[:, None] < 0).mean(axis=1),
    ))


def _diagnostics(X, logits, v, seed):
    """Only inputs and predictions are available to these diagnostics."""
    endpoint = logits[:, -1] - logits[:, 0]
    np.testing.assert_allclose(v.sum(axis=1), endpoint, atol=1e-12, rtol=1e-12)
    q = expit(logits)
    gap = np.column_stack((q[:, 0], q[:, -1], q[:, -1] - q[:, 0], endpoint))
    profile = np.column_stack((gap, q[:, 1:-1], X))
    stats = _contrast(v)
    contrast = np.column_stack((profile, *stats.values()))
    shuffled = v[:, np.random.default_rng(seed).permutation(v.shape[1])]
    methods = {
        "gap": gap,
        "profile": profile,
        "contrast": contrast,
        "ordered": np.column_stack((contrast, _shape(v, endpoint))),
        "permuted": np.column_stack((contrast, _shape(shuffled, endpoint))),
    }
    return methods, stats


def _task(config, n_high, seeds):
    train_seed, query_seed, model_seed, permutation_seed = seeds
    train = generate("credit", config["n_train"], train_seed, n_high=n_high)
    new = generate("credit", config["queries"], query_seed, segment="high")
    model = CatBoostClassifier(
        **config["model"], random_seed=model_seed, thread_count=1,
        verbose=False, allow_writing_files=False,
    ).fit(train.X, train.y)

    grid = [scenario(new, amount) for amount in config["amounts"]]
    path = extract_path(model, np.vstack([s.X for s in grid]))
    logits = path.raw[:, -1].reshape(len(grid), -1).T
    n = len(new.X)
    v = path.increments[-n:] - path.increments[:n]
    methods, stats = _diagnostics(grid[0].X, logits, v, permutation_seed)

    p = np.column_stack([s.p for s in grid])
    q = expit(logits)
    pred_high = model.predict_proba(new.X, thread_count=1)[:, 1]
    change = q[:, -1] - q[:, 0]
    steps = np.diff(q, axis=1)
    data = {
        "amount": new.amount, "revenue": new.revenue,
        "p_high": new.p, "q_high": pred_high,
        "mae_high": np.abs(pred_high - new.p),
        "mae_gap": np.abs(change - (p[:, -1] - p[:, 0])),
        "reverse": (change < -1e-12).astype(int),
        "flat": (np.abs(change) <= 1e-12).astype(int),
        "reverse_any": (steps < -1e-12).any(axis=1).astype(int),
        "flat_any": (np.abs(steps) <= 1e-12).any(axis=1).astype(int),
        **stats,
    }
    for j, a in enumerate(config["amounts"]):
        data[f"p{a}"] = p[:, j]
        data[f"q{a}"] = q[:, j]
        data[f"mae{a}"] = np.abs(p[:, j] - q[:, j])
    return methods, data


def _recall(target, scores):
    k = len(target) // 10
    top = np.argsort(-target, kind="stable")[:k]
    chosen = np.argsort(-scores, kind="stable")[:k]
    return np.intersect1d(top, chosen).size / k


def _pair(config, n_high, seeds):
    development, dev = _task(config, n_high, seeds[:4])
    test, rows = _task(config, n_high, seeds[4:8])
    metrics = {name: float(values.mean()) for name, values in rows.items()
               if name not in ("amount", "revenue")}
    for method in development:
        reg = ExtraTreesRegressor(**config["regressor"], n_jobs=1, random_state=seeds[8])
        reg.fit(development[method], dev["mae_gap"])
        scores = reg.predict(test[method])
        rows["score_" + method] = scores
        metrics["recall_" + method] = _recall(rows["mae_gap"], scores)
    metrics["gain"] = metrics["recall_contrast"] - metrics["recall_profile"]
    metrics["order_gain"] = metrics["recall_ordered"] - metrics["recall_contrast"]
    metrics["shuffle_gain"] = metrics["recall_ordered"] - metrics["recall_permuted"]
    return metrics, rows


def _interval(gain, indices):
    lo, hi = np.quantile(gain[indices].mean(axis=1), [0.025, 0.975])
    return {"gain": float(gain.mean()), "gain_low": float(lo), "gain_high": float(hi)}


def _save(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def run(config: dict, out: Path) -> dict:
    """Run all paired cells, write raw observations and aggregate paired gains."""
    levels, reps = config["n_high"], config["replicates"]
    if config["amounts"] != [25, 30, 35, 40, 45, 50] or config["queries"] < 10:
        raise ValueError("Expected the six prespecified amounts and at least 10 queries")
    if reps < 2 or not levels or len(set(levels)) != len(levels):
        raise ValueError("Expected at least two repeats and unique n_high levels")
    out.mkdir(exist_ok=True, parents=True)
    children = np.random.SeedSequence(config["seed"]).spawn(reps + 1)
    draws = np.random.default_rng(children[-1]).integers(
        reps, size=(config["bootstrap_resamples"], reps)
    )
    cells = []
    with (out / "credit_rows.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        for rep, child in enumerate(children[:-1]):
            seeds = child.generate_state(9).tolist()
            for n_high in levels:
                metrics, rows = _pair(config, n_high, seeds)
                if not cells:
                    writer.writerow(["replicate", "n_high", "row", *rows])
                for i, values in enumerate(zip(*rows.values(), strict=True)):
                    writer.writerow([rep, n_high, i, *values])
                cells.append({"replicate": rep, "n_high": n_high, **metrics})
    _save(out / "credit_replicates.csv", cells)
    summaries = []
    gains = []
    for n_high in levels:
        subset = [row for row in cells if row["n_high"] == n_high]
        gain = np.array([row["gain"] for row in subset])
        gains.append(gain)
        means = {k: float(np.mean([row[k] for row in subset])) for k in subset[0]
                 if k not in ("replicate", "n_high")}
        summaries.append({"n_high": n_high, **means, **_interval(gain, draws)})
    _save(out / "credit_summary.csv", summaries)
    pooled = _interval(np.mean(gains, axis=0), draws)
    threshold = config["min_gain"]
    verdict = ("promising" if pooled["gain_low"] > threshold else
               "below_target" if pooled["gain_high"] < threshold else "inconclusive")
    return {"rows": len(cells) * config["queries"], "pairs": len(cells),
            **pooled, "verdict": verdict}
