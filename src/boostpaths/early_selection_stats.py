"""044. Rebuild both selectors and paired inference from aggregate measurements."""
from itertools import product

import numpy as np

from . import early_core as ec, temporal_core as c

TRAIN_REPS = 24
METHODS = ("tune", "base", "C")
BASE = ("conservative", "trees", "leaves", "first_single", "energy", "A",
        "train", "train_auc", "validation", "validation_auc")
SELECTION = {"holdout": -.00025, "test": .002}
STABILITY = {"spread": 0., "absolute": 0., "test": .002, "holdout": .002, "auc_deficit": .005}
METRICS = ("train", "validation", "test", "holdout", "spread", "absolute", "future",
           "harm", "auc_test", "auc_holdout", "auc_drop", "auc_loss", "collapsed")
BOOTSTRAPS = 20000


def groups(reps):
    return product(ec.WORLDS, range(reps), ec.PROFILES)


def _design(rows, fields):
    X = np.array([[r[k] for k in fields] for r in rows], dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite selection data")
    return X


def ridge(X, y, new):
    """Standardize on panel 2 only. The intercept is unpenalized."""
    center, sd = X.mean(axis=0), X.std(axis=0)
    scale = np.divide(1., sd, out=np.zeros_like(sd), where=sd >= 1e-12)
    Z = (X - center) * scale
    intercept = y.mean()
    coef = np.linalg.solve(Z.T @ Z + np.eye(X.shape[1]), Z.T @ (y - intercept))
    pred = np.maximum(0., intercept + ((new - center) * scale) @ coef)
    return pred, dict(center=center.tolist(), scale=scale.tolist(),
                      intercept=intercept, coef=coef.tolist())


def select(train, candidates, reps):
    for rows, size in ((train, TRAIN_REPS), (candidates, reps)):
        keys = [(r["world"], r["rep"], r["profile"], r["start"]) for r in rows]
        if (keys != [(*g, j) for g in groups(size) for j in range(8)]
                or any(r["conservative"] != int(r["profile"] == "conservative") for r in rows)):
            raise ValueError("Incomplete or misordered groups of eight")
    y = np.abs(np.diff(_design(train, ("test", "far")), axis=1)).ravel()
    estimates = {"tune": _design(candidates, ("tune",)).ravel()}
    fits = {}
    for name, fields in (("base", BASE), ("C", (*BASE, "C"))):
        estimates[name], fit = ridge(_design(train, fields), y, _design(candidates, fields))
        fits[name] = dict(fields=fields, **fit)
    forecasts = [dict(**r, pred_base=estimates["base"][i], pred_C=estimates["C"][i])
                 for i, r in enumerate(candidates)]
    best = {k: a.reshape(-1, 8).argmin(axis=1) for k, a in estimates.items()}
    choices = [dict(world=w, rep=r, profile=p, **{k: int(v[i]) for k, v in best.items()})
               for i, (w, r, p) in enumerate(groups(reps))]
    return choices, {"models.json": c.encode(fits), "predictions.csv.gz": c.packed(forecasts),
                     "choices.csv": c.csv_bytes(choices)}


def _weights(reps):
    """Counts of resampled histories. All profiles, methods and futures move together."""
    rng = np.random.default_rng(44001)
    offset = np.arange(BOOTSTRAPS)[:, None] * reps
    blocks = []
    for _ in ec.WORLDS:
        draw = rng.integers(reps, size=(BOOTSTRAPS, reps))
        counts = np.bincount((draw + offset).ravel(), minlength=BOOTSTRAPS * reps)
        blocks.append(counts.reshape(BOOTSTRAPS, reps))
    return np.column_stack(blocks) / (len(ec.WORLDS) * reps)


def _panels(periods, choices, reps):
    """Align the same selected start with every outcome and reconstruct all gaps."""
    scores = {}
    for row in periods:
        key = tuple(row[k] for k in ("world", "rep", "profile", "start", "period"))
        if key in scores:
            raise ValueError("Duplicate score")
        scores[key] = row
    panels = {h: [] for h in ec.FUTURES}
    for choice, group in zip(choices, groups(reps), strict=True):
        if tuple(choice[k] for k in ("world", "rep", "profile")) != group:
            raise ValueError("Decision assigned to the wrong group")
        selected = {i: {p: scores.pop((*group, i, p)) for p in (*c.PERIODS, *ec.FUTURES)}
                    for i in sorted({choice[m] for m in METHODS})}
        for h in ec.FUTURES:
            gaps = []
            for m in METHODS:
                scores_for_start = selected[choice[m]]
                gap = ec.gap(scores_for_start, h)
                gap["collapsed"] = scores_for_start["train"]["constant"]
                gaps.append(gap)
            panels[h].append([[g[k] for k in METRICS] for g in gaps])
    if scores:
        raise ValueError("Unexpected evaluation records")
    shape = (len(ec.WORLDS) * reps, len(ec.PROFILES), len(METHODS), len(METRICS))
    return {h: np.asarray(data, dtype=float).reshape(shape) for h, data in panels.items()}


def summarize(periods, choices, reps):
    weights = _weights(reps)
    means, contrasts, changes = [], [], {}
    for label in ("all", *ec.PROFILES):
        group = [r for r in choices if label == "all" or r["profile"] == label]
        changes[label] = dict(groups=len(group), **{
            m: sum(r[m] != r["C"] for r in group) for m in METHODS[:2]})
    for h, data in _panels(periods, choices, reps).items():
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite evaluation data")
        for i, label in enumerate(("all", *ec.PROFILES)):
            panel = data.mean(axis=1) if i == 0 else data[:, i - 1]
            for m, values in zip(METHODS, panel.mean(axis=0), strict=True):
                means.append(dict(horizon=h, profile=label, method=m,
                                  **dict(zip(METRICS, values, strict=True))))
            for j, control in enumerate(METHODS[:2]):
                delta = panel[:, 2] - panel[:, j]
                # Positive deficit means lower holdout AUC under the C selector.
                deficit = -delta[:, METRICS.index("auc_holdout")]
                effects = np.column_stack((delta, deficit))
                q = np.quantile(weights @ effects, [.025, .975, .05/4, 1-.05/4, 1-.05/10], axis=0)
                for k, field in enumerate((*METRICS, "auc_deficit")):
                    contrasts.append(dict(horizon=h, profile=label, control=control, field=field,
                                          mean=effects[:, k].mean(), low=q[0, k], high=q[1, k],
                                          low4=q[2, k], upper4=q[3, k], upper10=q[4, k]))
    main = {m: {r["field"]: r for r in contrasts
                if r["horizon"] == "far" and r["profile"] == "all" and r["control"] == m}
            for m in METHODS[:2]}
    useful = all(row[k]["upper4"] < threshold
                 for row in main.values() for k, threshold in SELECTION.items())
    excluded = any(row["holdout"]["low4"] >= SELECTION["holdout"] for row in main.values())
    stable = all(row["collapsed"]["mean"] <= 0 and
                 all(row[k]["upper10"] < threshold for k, threshold in STABILITY.items())
                 for row in main.values())
    summary = dict(continue44=True, histories=len(ec.WORLDS) * reps,
                   changes=changes, useful=useful, useful_far_excluded=excluded,
                   stable=stable, primary=main)
    return {"summary.json": c.encode(summary), "means.csv": c.csv_bytes(means),
            "contrasts.csv": c.csv_bytes(contrasts)}
