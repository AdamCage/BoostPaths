"""049 supplement. Redraw only the diagnostic labels of the smallest 047 budget."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import early_core as ec, early_diagnostics as diag, early_small as small
from . import factorial_noise as noise, temporal_core as c

ARCHIVE = Path("results/047")
DRAWS = 10000
METHODS = ("base", "order")
FIELDS = ("variance", "squared_bias", "expected_mse", "observed_mse")


def keys():
    return [(w, r) for w, r, mode, n in small.keys() if mode == "budget" and n == 1000]


@lru_cache(maxsize=1)
def _archive(folder):
    """Keep only the fixed expected R, matched forecasts and identifying hashes."""
    manifest = json.loads((folder / "manifest.json").read_bytes())

    def selected(name):
        if manifest["stage"] != 47 or c.digest(folder / name, True) != manifest["files"][name]:
            raise ValueError(f"{name} differs from the 047 manifest")
        records = {}
        for r in c.table(folder / name):
            if (r["mode"], r["n"], r["horizon"]) != ("budget", "1000", "far"):
                continue
            key = r["world"], int(r["rep"])
            if key in records:
                raise ValueError(f"Duplicate 047 record in {name}")
            records[key] = r
        if set(records) != set(keys()):
            raise ValueError(f"Incomplete 047 archive in {name}")
        return records

    forecasts, targets = selected("forecasts.csv"), selected("targets.csv")
    data = {}
    for key, f in forecasts.items():
        t = targets[key]
        identity = {k: f[k] for k in (*ec.PROFILES, "test_x", "target_x")}
        if any(t[k] != v for k, v in identity.items()):
            raise ValueError(f"Different 047 model or cohort hashes for {key}")
        if float(t["expected_holdout"]) - float(t["expected_test"]) != float(t["expected"]):
            raise ValueError(f"Invalid expected 047 change for {key}")
        data[key] = identity, {m: float(f[m]) for m in METHODS}, float(t["expected"])
    return data


def _replay(z, y, p, designs, forecasts, target, seed):
    """Use a shared response matrix, one row per paired diagnostic redraw."""
    totals, weights = {}, []
    for name in METHODS:
        features, shift = designs[name]
        result = noise.decompose(features, shift, z, y, p, target, penalty=.05)
        if not np.isclose(result["prediction"], forecasts[name], atol=1e-10, rtol=0.):
            raise ValueError(f"{name} forecast differs from 047")
        totals.update({name + "_" + field: result[field] for field in FIELDS})
        weights.append(noise._weights(features, shift, .05))
    rng = np.random.default_rng(seed)
    labels = rng.random((DRAWS, len(y))) < p
    predicted = diag.conditional(z, labels) @ np.column_stack(weights)
    return totals, np.square(predicted - target)


def job(key):
    """Return one aggregate record and (10000, 2) squared errors, base then order."""
    identity, forecasts, target = _archive(ARCHIVE)[key]
    key4 = (*key, "budget", 1000)
    seed = small.seed_for(key4)
    # _fit calls 047 past() and isolates train, tuning and calibration from diagnosis.
    history, fits, fingerprints = small._fit(key4)
    diagnostic = history["validation"]
    new = ec.new_x(seed, blind=True)

    def digest(period):
        return sha256(np.ascontiguousarray(new[period], dtype="<f8").tobytes()).hexdigest()

    if identity != dict(**fingerprints, test_x=digest("test"), target_x=digest("far")):
        raise ValueError(f"Replayed models or feature matrices differ from 047 for {key}")
    if len(diagnostic.y) != 150:
        raise ValueError("Expected 150 diagnostic labels")
    groups = [fits[p] for p in ec.PROFILES]
    seeds = (seed + 40, seed + 41)
    z, base, order, _ = diag._matrices(groups, diagnostic.X, seeds)

    def means(period):
        _, b, o, _ = diag._matrices(groups, new[period], seeds)
        return b.mean(axis=0), o.mean(axis=0)

    b0, q0 = means("test")
    b1, q1 = means("far")
    designs = dict(base=(base, b1-b0),
                   order=(np.column_stack((base, order)), np.r_[b1-b0, q1-q0]))
    totals, errors = _replay(z, diagnostic.y, diagnostic.p, designs, forecasts, target, seed + 60)
    return dict(world=key[0], rep=key[1], **totals), errors
