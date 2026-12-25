"""047. Nested mature samples, label-free forecasts and separate outcome replay."""
from hashlib import sha256
from itertools import product

import numpy as np
from scipy.special import expit, xlogy

from . import early_core as ec, early_diagnostics as diag, early_paths
from . import temporal_core as c


MODES = ("budget", "train")
SIZES = (1000, 3000, 5000, 10000)
HORIZONS = ("h0", "far", "joint")
_MAXIMA = (10000, 800, 1500, 1500, 1500)


def keys():
    return list(product(ec.WORLDS, range(32), MODES, SIZES))


def seed_for(key):
    world, rep, mode, n = key
    if rep not in range(32) or mode not in MODES or n not in SIZES:
        raise ValueError("Invalid 047 history")
    return 147000000 + 100000 * ec.WORLDS.index(world) + 100 * rep


def past(key):
    """Draw at fixed maxima before taking prefixes, including the outcome uniforms."""
    world, _, mode, n = key
    seed = seed_for(key)
    sizes = ((n // 2, n // 20, *([3 * n // 20] * 3)) if mode == "budget"
             else (n, 800, 1200, 1200, 1200))
    result = {}
    for j, (role, maximum, size) in enumerate(zip(ec.PAST, _MAXIMA, sizes, strict=True), 1):
        source = c.draw(world, maximum, seed + j)
        result[role] = c.Cohort(source.X[:size].copy(), source.y[:size].copy(),
                                source.p[:size].copy())
    return result


def _fit(key):
    historical = past(key)
    training = {r: c.Cohort(historical[r].X, historical[r].y) for r in ("train", "tune", "cal")}
    fits = ec.fit(training, seed_for(key))
    fingerprints = {p: item.fingerprint() for p, item in ec.chosen(fits).items()}
    return historical, fits, fingerprints


def predict(key):
    """Seal three forecasts before generating a test, future or audit outcome."""
    world, rep, mode, n = key
    seed = seed_for(key)
    historical, fits, fingerprints = _fit(key)
    new = ec.new_x(seed, blind=True)
    view = [new[r] for r in ("test", *HORIZONS)]
    v = historical["validation"]
    predictions = diag.forecast([fits[p] for p in ec.PROFILES], c.Cohort(v.X, v.y),
                                view, (seed + 40, seed + 41))
    if predictions[1] != predictions[2]:
        raise ValueError("Forecast changed between far and joint despite identical X")
    rows = [dict(world=world, rep=rep, mode=mode, n=n, train_n=len(historical["train"].y),
                 diagnostic_n=len(v.y), horizon=h, **fingerprints, **prediction)
            for h, prediction in zip(HORIZONS, predictions, strict=True)]
    return (rows,)


def _complexity(steps):
    """Uncalibrated tail only, with the same denominator and zero rule as 045."""
    v = steps[:, 1:]
    ordered = np.sort(v, axis=1)
    net = ordered.sum(axis=1)
    centered = ordered - net[:, None] / max(1, v.shape[1])
    cpi = 2 * np.square(centered).sum(axis=1)
    curvature = np.square(np.diff(v, axis=1)).sum(axis=1)
    local = np.divide(curvature, cpi, out=np.ones_like(cpi), where=cpi > early_paths._EPS) - 1
    cancellation = 2 * np.minimum(np.maximum(ordered, 0).sum(axis=1),
                                  np.maximum(-ordered, 0).sum(axis=1))
    C, Cpi = curvature.mean(), cpi.mean()
    return dict(C=C, Cpi=Cpi, C_relative=C / Cpi - 1 if Cpi > early_paths._EPS else 0.,
                A=cancellation.mean(), C_local=local.mean())


def _score(block, z):
    y, p = block.y, block.p
    if y.min() != y.max():
        return c.score(y, z, p)
    # Small Within cohorts can contain only one class. Retain all defined quantities.
    prob = expit(z)
    rate = float(y.mean())
    ideal = -(xlogy(p, p) + xlogy(1. - p, 1. - p)).mean()
    risk = (np.logaddexp(0., z) - p * z).mean()
    return dict(loss=ec.binary_loss(y, z), auc=np.nan, gini=np.nan,
                brier=np.square(prob - y).mean(), calibration=prob.mean() - rate,
                slope=np.nan, rate=rate, predicted=prob.mean(),
                risk=risk, ideal=ideal, excess=risk - ideal)


def _evaluate(values, blocks):
    if all(b.y.min() != b.y.max() for b in blocks.values()):
        return ec.evaluate(values, blocks)
    scores = {r: _score(b, values[r]) for r, b in blocks.items()}
    gaps = {}
    train, within = scores["train"], scores["within"]
    for h in HORIZONS:
        g = ec.gap(scores, h)
        g.update(collapsed=int(np.ptp(values["train"]) <= 1e-12),
                 same_time=within["loss"] - train["loss"],
                 auc_same_time=train["auc"] - within["auc"],
                 auc_gap=train["auc"] - scores[h]["auc"],
                 auc_spread=np.std([scores[r]["auc"] for r in (*c.PERIODS, h)]),
                 abs_bias=abs(scores[h]["calibration"]), brier=scores[h]["brier"])
        for field in ("excess", "ideal", "risk"):
            g[field + "_shift"] = scores[h][field] - scores["h0"][field]
        gaps[h] = g
    return scores, gaps


def reveal(key):
    """Replay the same fitted pair and attach assessment-only outcomes and paths."""
    world, rep, mode, n = key
    seed = seed_for(key)
    historical, fits, fingerprints = _fit(key)
    future = ec.futures(world, seed, blind=True)
    blocks = {r: historical[r] for r in ("train", "within", "validation")}
    blocks.update({r: future[r] for r in ("test", *HORIZONS)})
    audit = c.draw(world, 2400, seed + 8)
    identity = dict(world=world, rep=rep, mode=mode, n=n)
    scores, metrics, gaps = {}, [], []
    for profile, item in ec.chosen(fits).items():
        values = {r: item.z(b.X) for r, b in blocks.items()}
        scores[profile], differences = _evaluate(values, blocks)
        unit = dict(**identity, profile=profile)
        gaps.extend(dict(**unit, horizon=h, **row) for h, row in differences.items())
        # Audit is not part of fitting, forecasting, the target or any original gap.
        for period, block in {**blocks, "audit": audit}.items():
            score = (_score(audit, item.z(audit.X)) if period == "audit"
                     else scores[profile][period])
            steps, _ = c.trace(item.model, block.X, item.trees)
            metrics.append(dict(**unit, period=period, **score, **_complexity(steps),
                                trees=item.trees, start=item.start, events=int(block.y.sum()),
                                rows=len(block.y)))

    def digest(period):
        return sha256(np.ascontiguousarray(blocks[period].X, dtype="<f8").tobytes()).hexdigest()

    targets = []
    m, k = (scores[p] for p in ec.PROFILES)
    for h in HORIZONS:
        row = dict(**identity, horizon=h, **fingerprints, test_x=digest("test"), target_x=digest(h))
        for source, field in (("expected", "risk"), ("observed", "loss")):
            de = m["test"][field] - k["test"][field]
            dh = m[h][field] - k[h][field]
            row.update({source + "_test": de, source + "_holdout": dh, source: dh - de})
        targets.append(row)
    return metrics, gaps, targets
