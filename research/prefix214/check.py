"""Audit 214 with the standard library only, including the 211 input controls.

The journal contains mean prefix probabilities over refitted trees. One can
bound the underlying depth histogram but recomputing each posterior or each
prediction from its digest would require the training replay.
"""
from itertools import product
from math import ceil, fsum, isfinite
from pathlib import Path
from statistics import mean
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import _sha
from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import archive, close, require
from research.pilot211 import check as pilot


CUTS = {"local": 0, "prefix": -1, "common": -2}
MODES = tuple(f"{criterion}_{kind}" for criterion, kind in product(("gain", "bf"), CUTS))
METRICS = (*pilot.VALUES, "depth", "joint", "prefix", "delta", "win", "vs_local", "better")
ADDED = {"depth", "joint", "posterior"}


def _registered():
    require(_sha(214) == "3b1845dfcbeecd2d5ae54c5a57223a18b40474a1efc2e9d51920d20fd3709aa2",
            "214 frozen protocol")
    cfg = _protocol(214)
    panel, refs = pilot._registered()
    expected = {}
    for model in MODES:
        criterion, kind = model.split("_")
        expected[model] = dict(pilot.BASE, scale=True, integrated=criterion == "bf", cut=CUTS[kind])
    require(cfg["models"] == expected and cfg["order"] == list(refs) and cfg["panel"] == panel,
            "214 six profiles, source order or 211 strata")
    points = pilot._points(panel, refs, archive(211, 664))
    return {t: points[t, "scale"] for t in refs}


def _prefix(r, key):
    """Check switch probabilities against integral numbers of trees and levels."""
    n, d, joint = r["rounds"], r["depth"], r["joint"]
    p = r["posterior"]
    require(type(d) in (float, int) and 0 <= d <= 4 and type(joint) is int and 0 <= joint <= n
            and isinstance(p, list) and len(p) == 5
            and all(type(x) in (float, int) and isfinite(x) and 0 <= x <= 1 for x in p)
            and abs(fsum(p)-1.) <= 1e-10, (key, "214 depth, joint count or probability vector"))
    total = round(d*n)
    close(d, total/n)
    prefix = fsum(i*x for i, x in enumerate(p))
    kind = key[2].split("_")[1]

    # Every tree with a joint split must have depth >= 1. For k=1,...,4
    # a tree contributes at most one unit to P(L>=k), and only when D>=k.
    needed = [ceil(n*fsum(p[k:])-1e-9) for k in range(1, 5)]
    needed[0] = max(needed[0], joint)
    require(sum(needed) <= total and 0 <= prefix <= d+1e-10, (key, "impossible prefix depths"))

    # Quaternary trees have at most 1+4+...+4^(D-1) active parents.
    # This is convex in D. At a fixed total it is largest when full trees
    # absorb as many levels as possible, with at most one shorter tree.
    capacity = (0, 1, 5, 21, 85)
    max_active = (total//4)*capacity[4] + capacity[total % 4]
    if kind == "local":
        require(p == [1., 0., 0., 0., 0.], (key, "local prefix must be zero"))
    if kind == "common":
        counts = [round(x*n) for x in p]
        require(sum(counts) == n and all(abs(x*n-c) <= 1e-9 for x, c in zip(p, counts))
                and sum(i*c for i, c in enumerate(counts)) == total and joint <= n-counts[0],
                (key, "common prefix must be the empirical depth histogram"))
        close(prefix, d)
        max_active = sum(c*b for c, b in zip(counts, capacity))
    require(r["active"] <= max_active, (key, "too many active parents for observed depths"))
    return prefix


def _points(controls, rows):
    jobs = ((t, c["seed"], m) for t, c in controls.items() for m in MODES)
    points, seen = {}, {}
    for key, r in zip(jobs, rows, strict=True):
        t, _, m = key
        control = controls[t]
        # The six trajectories use the same path-1 bounds and stopping rule
        # as the pilot. Only their inputs must equal the scale control.
        pilot._fit({k: v for k, v in r.items() if k not in ADDED}, key, control)
        require(ADDED <= r.keys() and r["inputs"] == control["inputs"], (key, "214 pilot inputs"))
        for digest, fields in (("pred", ("auc", "logloss")),
                               ("curve", ("valid", "rounds", "evaluated", "slope"))):
            for row in (control, r):
                values = tuple(row[k] for k in fields)
                require(seen.setdefault((t, digest, row[digest]), values) == values,
                        (key, "214 inconsistent digest", digest))
        points[t, m] = {k: v for k, v in r.items() if k != "posterior"}
        points[t, m].update(prefix=_prefix(r, key), panel=control["panel"])

    require(len(points) == 498, "214 source grid")
    for (t, m), v in points.items():
        local = m.split("_")[0] + "_local"
        delta = v["logloss"] - controls[t]["logloss"]
        gap = v["logloss"] - points[t, local]["logloss"]
        v.update(delta=delta, win=int(delta < -1e-12), vs_local=gap, better=int(gap < -1e-12))
    return points


def check214():
    controls = _registered()
    points = _points(controls, archive(214, 498))
    _table(214, "tasks", "task model", list(points.values()))
    means = []
    for panel in ("cap", "rest", "all"):
        tasks = [t for t, r in controls.items() if panel == "all" or r["panel"] == panel]
        for m in MODES:
            metrics = {k: mean(points[t, m][k] for t in tasks) for k in METRICS}
            means.append(dict(panel=panel, model=m, **metrics))
    _table(214, "means", "panel model", means)
    print("214 verified 83 paired scale controls from 211, 498 trajectories and 18 means.")


if __name__ == "__main__":
    check214()
