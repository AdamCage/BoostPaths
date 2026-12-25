"""048–050. Common nested cohorts and reusable LightGBM fits for the factorial design."""
from itertools import product

import numpy as np

from . import early_core as ec, early_small, temporal_core as c


TRAIN = (500, 5000)
LEVELS = (150, 1500)
CELLS = tuple(product(TRAIN, LEVELS, LEVELS, LEVELS))
_MAXIMA = (5000, 800, 1500, 1500, 1500)


def _reps(stage):
    if stage not in (48, 49, 50):
        raise ValueError("Invalid factorial stage")
    return range(64 if stage == 50 else 96)


def keys(stage):
    return list(product(ec.WORLDS, _reps(stage)))


def seed(stage, key):
    world, rep = key
    if rep not in _reps(stage):
        raise ValueError("Invalid factorial replicate")
    base = 150000000 if stage == 50 else 148000000
    return base + 100000 * ec.WORLDS.index(world) + 100 * rep


def past(stage, key):
    """Draw once at each role's maximum size before taking any prefixes."""
    initial = seed(stage, key)
    return {role: c.draw(key[0], size, initial + j)
            for j, (role, size) in enumerate(zip(ec.PAST, _MAXIMA, strict=True), 1)}


def prefix(cohort, n):
    """Isolate a mature training sample without exposing simulation probabilities."""
    if not 0 < n <= len(cohort.y):
        raise ValueError("Invalid mature sample size")
    return c.Cohort(cohort.X[:n].copy(), cohort.y[:n].copy())


def _grid(original, tunes, cals):
    """Share read-only boosters, never the mutable candidate records or parameter maps."""
    grid = {(t, a): {p: [] for p in ec.PROFILES} for t, a in product(tunes, cals)}
    for profile, items in original.items():
        for item in items:
            # ec.fit already evaluated the first pair of tuning and calibration prefixes.
            params = {(item.trees, LEVELS[0]): item.params}
            for tune_n, tune in tunes.items():
                if tune_n == LEVELS[0]:
                    losses = item.losses
                else:
                    losses = tuple(ec.binary_loss(tune.y, c.predict(item.model, tune.X, length))
                                   for length in ec.LENGTHS)
                selected = int(np.argmin(losses))
                trees = min(ec.LENGTHS[selected], item.model.num_trees())
                for cal_n, cal in cals.items():
                    # Equal prefixes on the same model use exactly the same calibration.
                    if (trees, cal_n) not in params:
                        z = c.predict(item.model, cal.X, trees)
                        params[trees, cal_n] = {
                            "raw": (0., 1.), "offset": ec.calibrate(z, cal.y, False),
                            "slope": ec.calibrate(z, cal.y, True)}
                    grid[tune_n, cal_n][profile].append(ec.Candidate(
                        item.model, item.start, trees, losses[selected], losses,
                        params[trees, cal_n].copy()))
    return grid


def variants(stage, key, history):
    """Yield (train_n, tune_n, cal_n, fits), independent of the diagnostic size."""
    initial = seed(stage, key)
    levels = LEVELS[:1] if stage == 50 else LEVELS
    tunes = {n: prefix(history["tune"], n) for n in levels}
    cals = {n: prefix(history["cal"], n) for n in levels}
    for train_n in (TRAIN[:1] if stage == 50 else TRAIN):
        blocks = dict(train=prefix(history["train"], train_n),
                      tune=tunes[levels[0]], cal=cals[levels[0]])
        original = ec.fit(blocks, initial)
        for (tune_n, cal_n), fits in _grid(original, tunes, cals).items():
            yield train_n, tune_n, cal_n, fits


def compare(stage, key, history):
    """Audit the optimization by independently refitting every scoring configuration."""
    rows = []
    for train_n, tune_n, cal_n, fits in variants(stage, key, history):
        blocks = dict(train=prefix(history["train"], train_n),
                      tune=prefix(history["tune"], tune_n), cal=prefix(history["cal"], cal_n))
        direct = ec.fit(blocks, seed(stage, key))
        if list(ec.validation(fits)) != list(ec.validation(direct)):
            raise ValueError("Validation grid or selected prefix differs from ec.fit")
        for p in ec.PROFILES:
            for a, b in zip(fits[p], direct[p], strict=True):
                if a.params != b.params or a.fingerprint() != b.fingerprint():
                    raise ValueError("Model or calibration differs from ec.fit")
                for scale in ec.SCALES:
                    x = history["within"].X
                    if not np.array_equal(a.z(x, scale), b.z(x, scale)):
                        raise ValueError("Prediction differs from ec.fit")
        rows.append(dict(train_n=train_n, tune_n=tune_n, cal_n=cal_n,
                         **{p: m.fingerprint() for p, m in ec.chosen(fits).items()}))
    return rows


def evaluate(fits, history, train_n, future):
    """Assess one fitted pair once, with full Within and Validation cohorts."""
    if "test" not in future or set(future).intersection(ec.PAST):
        raise ValueError("Expected Test and distinct future periods")
    train = history["train"]
    if not 0 < train_n <= len(train.y):
        raise ValueError("Invalid training size")
    blocks = dict(train=c.Cohort(train.X[:train_n], train.y[:train_n], train.p[:train_n]),
                  within=history["within"], validation=history["validation"], test=future["test"])
    blocks.update(future)
    scores, metrics = {}, []
    for profile, item in ec.chosen(fits).items():
        for period, cohort in blocks.items():
            result = c.score(cohort.y, item.z(cohort.X), cohort.p)
            scores[profile, period] = result
            steps, _ = c.trace(item.model, cohort.X, item.trees)
            metrics.append(dict(profile=profile, period=period, **result,
                                **early_small._complexity(steps)))

    targets = []
    for horizon in future:
        if horizon == "test":
            continue
        changes = {}
        for p in ec.PROFILES:
            ref, new = scores[p, "test"], scores[p, horizon]
            changes["expected_" + p] = new["risk"] - ref["risk"]
            changes["observed_" + p] = new["loss"] - ref["loss"]
        targets.append(dict(horizon=horizon,
                            expected=changes["expected_free"] - changes["expected_conservative"],
                            observed=changes["observed_free"] - changes["observed_conservative"],
                            **changes))
    return metrics, targets
