"""049. Assess the frozen 048 ridge contrasts using diagnostic label probabilities."""
from functools import lru_cache
from pathlib import Path

from . import early_core as ec, factorial_core as fc, factorial_forecast as ff
from . import temporal_core as c
from .factorial_noise import decompose

TARGETS = Path("results/048/targets.csv.gz")


@lru_cache(maxsize=1)
def _targets():
    """Read the fixed expected loss changes once per worker, never redraw outcomes."""
    index = {}
    for row in c.table(TARGETS):
        key = (*ff.key_of(row, diagnostic=False), row["horizon"])
        if key in index:
            raise ValueError(f"Duplicate 048 target {key}")
        index[key] = (row["free"], row["conservative"], row["test_x"], row["target_x"],
                      float(row["expected"]))
    return index


def _checked_targets(identity, hashes):
    archive = _targets()
    results = {}
    for horizon in ff.HORIZONS:
        key = (*ff.key_of(identity, diagnostic=False), horizon)
        if key not in archive:
            raise ValueError(f"Missing 048 target {key}")
        *actual, expected = archive[key]
        if actual != [identity["free"], identity["conservative"], hashes["test"], hashes[horizon]]:
            raise ValueError(f"Different models or cohorts from 048 for {key}")
        results[horizon] = expected
    return results


def job(key):
    history = fc.past(48, key)
    diagnostic = history["validation"]
    future = ec.new_x(fc.seed(48, key), blind=True)
    hashes = {k: ff.digest(future[k]) for k in ("test", *ff.HORIZONS)}
    if hashes["far"] != hashes["joint"]:
        raise ValueError("Expected identical far and joint features")
    new = {h: future[h] for h in ("test", "h0", "far")}
    rows = []
    for identity, view in ff.views(key, history, new):
        targets = _checked_targets(identity, hashes)
        cell = {k: identity[k] for k in ("world", "rep", *ff.FACTORS[:3])}
        for n in fc.LEVELS:
            z = view["source"][0][:n]
            y, p = diagnostic.y[:n], diagnostic.p[:n]
            designs = list(ff.regressions(view, n))
            # Joint shares the far contrast of X means, but has its own true R.
            for h, j in zip(ff.HORIZONS, (0, 1, 1), strict=True):
                for method, features, shifts, penalty in designs:
                    result = decompose(features, shifts[j], z, y, p, targets[h], penalty)
                    rows.append(dict(**cell, diag_n=n, horizon=h, method=method, **result))
    return (rows,)
