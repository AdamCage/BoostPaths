"""Recompute experiment 002 from the stored predictions, without fitting models."""

import json
from pathlib import Path

import numpy as np
from scipy.special import logit


_METHODS = ("gap", "profile", "contrast", "ordered", "permuted")


def _check(condition, label):
    if not np.all(condition):
        raise ValueError(f"Credit verification failed for {label}")


def _close(observed, expected, label):
    _check(np.isclose(observed, expected, rtol=0, atol=1e-12), label)


def _table(path, axes, fields):
    """Sort by the complete Cartesian key and reject missing or duplicate rows."""
    with path.open(encoding="utf-8") as stream:
        names = stream.readline().strip().split(",")
        # Python float preserves round trips of serialized scores, including near ties.
        data = np.loadtxt(stream, delimiter=",", ndmin=2, converters=float)
    _check(len(names) == len(set(names)) and set(names) == set(axes) | set(fields), path.name)
    shape = tuple(len(values) for values in axes.values())
    _check(data.shape == (np.prod(shape), len(names)), path.name)
    _check(np.isfinite(data), path.name)
    order = np.lexsort([data[:, names.index(key)] for key in reversed(axes)])
    table = dict(zip(names, data[order].T.reshape(len(names), *shape), strict=True))
    for key, expected in zip(axes, np.ix_(*axes.values()), strict=True):
        _check(table[key] == expected, f"{path.name} {key}")
    return table


def _rows(rows, grid, trees):
    for col in ["amount", "revenue", "p_high", *(f"p{a}" for a in grid)]:
        _check(rows[col] == rows[col][:, :1], f"paired {col}")
    _check((rows["amount"] > 25) & (rows["amount"] <= 50), "amount")
    _check(rows["revenue"] > 0, "revenue")
    for a in [*grid, "_high"]:
        p, q = rows[f"p{a}"], rows[f"q{a}"]
        _check((0 < p) & (p < 1) & (0 < q) & (q < 1), f"probabilities {a}")
        _close(rows[f"mae{a}"], abs(q-p), f"mae{a}")
    _check(rows["p50"] > rows["p25"], "true response")
    # In this synthetic world log-odds are affine in the amount for a fixed company.
    slope = (logit(rows["p50"]) - logit(rows["p25"])) / 25
    for a in [*grid[1:-1], "_high"]:
        amount = rows["amount"] if a == "_high" else a
        _close(logit(rows[f"p{a}"]), logit(rows["p25"]) + slope * (amount-25), f"p{a}")

    gap = rows["q50"] - rows["q25"]
    error = abs(gap - (rows["p50"] - rows["p25"]))
    _close(rows["mae_gap"], error, "mae_gap")
    steps = np.diff(np.stack([rows[f"q{a}"] for a in grid]), axis=0)
    for flag, predicate in (("reverse", lambda v: v < -1e-12), ("flat", lambda v: abs(v) <= 1e-12)):
        _check(rows[flag] == predicate(gap), flag)
        _check(rows[flag + "_any"] == predicate(steps).any(axis=0), flag + "_any")

    active, mass, share = rows["active"], rows["mass"], rows["top_share"]
    _check((active >= 0) & (active <= trees) & (active % 1 == 0), "active")
    _check((mass >= 0) & ((mass == 0) == (active == 0)), "mass")
    _check((share >= 0) & (share <= 1) & ((active > 0) == (share > 0))
           & (active * share >= (active > 0).astype(float) - 1e-12), "top_share")
    _close(rows["cancellation"], mass - abs(logit(rows["q50"]) - logit(rows["q25"])),
           "cancellation")
    return error


def verify_credit(config: dict, out: Path) -> dict:
    """Check all levels, query rows, paired metrics and the bootstrap verdict."""
    reps = config["replicates"]
    levels, grid, n = sorted(config["n_high"]), config["amounts"], config["queries"]
    _check(len(levels) == len(set(levels)) and reps >= 2 and n >= 10, "design")
    _check(grid == [25, 30, 35, 40, 45, 50], "grid")
    cells = {"replicate": range(reps), "n_high": levels}
    fields = ["mae_gap", "reverse", "reverse_any", "flat", "flat_any", "active", "mass",
              "top_share", "cancellation", *(f"{name}{a}" for a in [*grid, "_high"]
                                              for name in ("p", "q", "mae"))]
    rows = _table(out / "credit_rows.csv", {**cells, "row": range(n)},
                  [*fields, "amount", "revenue", *("score_" + m for m in _METHODS)])
    error = _rows(rows, grid, config["model"]["iterations"])
    metrics = {name: rows[name].mean(axis=-1) for name in fields}

    def selected(values):
        # Secondary key is the original query index even if CSV rows were reordered.
        idx = np.broadcast_to(np.arange(n), values.shape)
        ranking = np.lexsort((idx, -values), axis=-1)
        return np.argsort(ranking, axis=-1) < n // 10

    truth = selected(error)
    for method in _METHODS:
        scores = rows["score_" + method]
        _check((scores >= 0) & (scores <= 2), "score_" + method)
        metrics["recall_" + method] = (selected(scores) & truth).sum(axis=-1) / (n // 10)
    metrics["gain"] = metrics["recall_contrast"] - metrics["recall_profile"]
    metrics["order_gain"] = metrics["recall_ordered"] - metrics["recall_contrast"]
    metrics["shuffle_gain"] = metrics["recall_ordered"] - metrics["recall_permuted"]
    paired = _table(out / "credit_replicates.csv", cells, metrics)
    for key, expected in metrics.items():
        _close(paired[key], expected, f"replicates {key}")

    # A single common weight vector per draw resamples whole paired replicates.
    rng = np.random.default_rng(np.random.SeedSequence(config["seed"], spawn_key=(reps,)))
    draws = rng.integers(reps, size=(config["bootstrap_resamples"], reps))
    weights = np.stack([(draws == i).mean(axis=1) for i in range(reps)], axis=1)
    by_level = weights @ metrics["gain"]
    means = {k: v.mean(axis=0) for k, v in metrics.items()}
    means["gain_low"], means["gain_high"] = np.percentile(by_level, [2.5, 97.5], axis=0)
    summary = _table(out / "credit_summary.csv", {"n_high": levels}, means)
    for key, expected in means.items():
        _close(summary[key], expected, f"summary {key}")

    low, high = np.percentile(by_level.mean(axis=1), [2.5, 97.5])
    threshold = config["min_gain"]
    verdict = "promising" if low > threshold else "below_target" if high < threshold else "inconclusive"
    expected = dict(rows=error.size, pairs=reps*len(levels), gain=float(metrics["gain"].mean()),
                    gain_low=float(low), gain_high=float(high), verdict=verdict)
    outcome = json.loads((out / "manifest.json").read_text(encoding="utf-8")).get("outcome", {})
    _check(set(outcome) == set(expected), "manifest outcome")
    for key in ("rows", "pairs", "verdict"):
        _check(outcome[key] == expected[key], f"manifest {key}")
    for key in ("gain", "gain_low", "gain_high"):
        _close(outcome[key], expected[key], f"manifest {key}")
    return expected
