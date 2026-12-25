"""Common evaluation for simulation and historical calendar windows."""
from collections import defaultdict

import numpy as np
from scipy.special import logit

from . import early_core as ec, temporal_core as c

FILES = ("metrics.csv.gz", "gaps.csv.gz", "validation.csv.gz", "models.csv", "drift.csv")
METHODS = tuple(f"{p}_{s}" for p in ec.PROFILES for s in ec.SCALES) + ("constant",)


def evaluate(blocks, fits):
    use = {k:v for k, v in blocks.items() if k not in ("cal", "tune")}
    lo = blocks["train"].X.min(axis=0)
    hi = blocks["train"].X.max(axis=0)
    drift = []
    for k, data in blocks.items():
        outside = ((data.X<lo) | (data.X>hi)).any(axis=1)
        drift.append(dict(period=k, n=len(data.y), events=int(data.y.sum()),
                          outside=outside.mean(), **c.tm.drift(blocks["train"].X, data.X)))
    metrics, gaps, info = [], [], []

    def store(method, values):
        scores, deltas = ec.evaluate(values, use)
        metrics.extend(dict(method=method, period=k, **r) for k, r in scores.items())
        gaps.extend(dict(method=method, horizon=k, **r) for k, r in deltas.items())
        return scores

    for p, item in ec.chosen(fits).items():
        raw = {k: item.z(v.X,"raw") for k,v in use.items()}
        info.append(dict(profile=p, start=item.start, length=item.trees, loss=item.val,
                         offset=item.params["offset"][0], a=item.params["slope"][0],
                         b=item.params["slope"][1], fingerprint=item.fingerprint()))
        reference = None
        for scale, (a, b) in item.params.items():
            scores = store(p+"_"+scale, {k: a+b*v for k,v in raw.items()})
            if reference is None:
                reference = scores
            elif any(scores[k]["auc"]!=reference[k]["auc"] for k in scores):
                raise ValueError(f"Ranks changed under calibration: {p}/{scale}")
    const = float(logit(blocks["cal"].y.mean()))
    store("constant", {k:np.full(len(v.y),const) for k,v in use.items()})
    return metrics, gaps, list(ec.validation(fits)), info, drift


def identify(batches, **keys):
    return [[dict(**keys, **r) for r in rows] for rows in batches]


def read_panel(folder, keys, horizons):
    """Check all four losses against the raw period archive and reconstruct the grid."""
    periods, candidates, chosen = {}, defaultdict(list), {}
    drifts = c.table(folder/"drift.csv")
    if len(drifts)!=len(keys)*(6+len(horizons)):
        raise ValueError("Missing timeline blocks")
    def key(r):
        return r["world"], int(r["rep"])
    for r in c.table(folder/"metrics.csv.gz"):
        periods[key(r),r["method"],r["period"]] = r
    for r in c.table(folder/"validation.csv.gz"):
        candidates[key(r),r["profile"]].append(r)
    for r in c.table(folder/"models.csv"):
        chosen[key(r),r["profile"]] = r
    if len(periods)!=len(keys)*len(METHODS)*(4+len(horizons)):
        raise ValueError("Incomplete period scores")
    panel = {}
    for r in c.table(folder/"gaps.csv.gz"):
        k = key(r)
        method, h = r["method"], r["horizon"]
        cells = [periods[k, method, j] for j in (*c.PERIODS, h)]
        losses = [float(a["loss"]) for a in cells]
        fields = {a:float(b) for a,b in r.items() if a not in ("world","rep","method","horizon")}
        checks = dict(zip((*c.PERIODS,"holdout"), losses, strict=True))
        checks.update(c.tm.gaps(losses), harm=max(losses[3]-losses[2],0.),
                      absolute=abs(losses[3]-losses[2]),
                      auc_holdout=float(cells[3]["auc"]))
        if any(fields[j]!=v for j,v in checks.items()) or (k,method,h) in panel:
            raise ValueError("Invalid gap")
        panel[k,method,h] = fields
    expected = {(k,m,h) for k in keys for m in METHODS for h in horizons}
    if set(panel)!=expected:
        raise ValueError("Incomplete panel")
    for k in keys:
        for p in ec.PROFILES:
            grid = candidates[k,p]
            best = min(grid, key=lambda a: float(a["loss"]))
            record = chosen[k,p]
            if ([(int(r["start"]), int(r["length"])) for r in grid] !=
                    [(j,t) for j in range(8) for t in ec.LENGTHS]
                    or best["actual"] != record["length"] or best["start"] != record["start"]
                    or best["loss"] != record["loss"] or float(record["b"]) <= 0):
                raise ValueError("Invalid selection")
    return panel, periods


def means(panel, periods, keys, horizons):
    result = []
    for h in horizons:
        for m in METHODS:
            group = [panel[k,m,h] for k in keys]
            d = {col:np.mean([r[col] for r in group]) for col in group[0]}
            for code, p in zip(("T","V","E","H","W"), (*c.PERIODS,h,"within"), strict=True):
                values = [periods[k,m,p] for k in keys]
                for col in values[0]:
                    if col not in ("world","rep","period","method"):
                        d[code+"_"+col] = np.mean([float(r[col]) for r in values])
            result.append(dict(horizon=h, method=m, **d))
    return result
