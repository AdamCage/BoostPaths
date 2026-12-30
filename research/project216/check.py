"""Audit 216 with the Python standard library.

The four stored probabilities are averages of level marginals. Their sum
is the expected number of common levels. The original weights of individual
assignments and the prediction vectors themselves require a training replay.
"""
from itertools import product
from math import ceil, fsum
from pathlib import Path
from statistics import mean
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import _sha
from research.confirm143.check_scale import _protocol, _table
from research.joint115.verify import archive, close, require
from research.pilot211 import check as pilot


BASES = ("labels", "code", "prototype")
MODES = ("local", *(f"{mode}_{basis}" for mode, basis in product(("prefix", "free"), BASES)))
EXTRA = {"posterior", "joint", "depth"}
METRICS = (*pilot.VALUES, "joint", "depth", "common", "delta", "win", "vs_prefix", "better")
MATCH = (*pilot.HASHES.split(), *(k for k in pilot.VALUES if k != "cpu"))


def _registered():
    require(_sha(216) == "cf438608472b7a120cc57a8e45f6cdbff89945e8ca24008a1b0a2b0e12623fbe",
            "216 frozen protocol")
    cfg = _protocol(216)
    panel, refs = pilot._registered()
    specs = {m: dict(pilot.BASE, scale=True, basis=m.split("_")[-1], free=not m.startswith("prefix_"))
             for m in MODES}
    require(cfg["models"] == specs and cfg["order"] == list(refs) and cfg["panel"] == panel,
            "216 recipes, sources or limit strata")
    points = pilot._points(panel, refs, archive(211, 664))
    return {t: points[t, "scale"] for t in refs}


def _levels(r, key):
    m = key[-1]
    n, d, joint, p = (r[k] for k in ("rounds", "depth", "joint", "posterior"))
    require(type(d) in (float, int) and 0 <= d <= 4 and type(joint) is int and 0 <= joint <= n
            and isinstance(p, list) and len(p) == 4
            and all(type(x) in (float, int) and 0 <= x <= 1+1e-10 for x in p),
            (key, "216 depth, joint count or marginal probabilities"))
    total = round(d*n)
    close(d, total/n)
    if m == "local":
        require(not any(p), (key, "common level in local control"))
    if m.startswith("prefix_"):
        require(all(a + 1e-10 >= b for a, b in zip(p, p[1:])), (key, "non-monotone prefix"))

    # At least ceil(n*p[j]) trees must reach level j. A tree reaching a
    # deeper level necessarily contains all previous levels even in free mode.
    needed = [ceil(n*max(p[j:])-1e-9) for j in range(4)]
    needed[0] = max(needed[0], joint)
    common = fsum(p)
    require(sum(needed) <= total and common <= d+1e-10, (key, "216 impossible level counts"))
    # Convex upper envelope from quaternary depths, with at most one
    # partially deep tree when maximizing capacity at a fixed level total.
    capacity = (0, 1, 5, 21, 85)
    require(r["active"] <= (total//4)*capacity[4] + capacity[total % 4],
            (key, "216 active parents"))
    return common


def _points(controls, rows):
    jobs = ((t, c["seed"], m) for t, c in controls.items() for m in MODES)
    points, seen = {}, {}
    for key, r in zip(jobs, rows, strict=True):
        t, _, m = key
        control = controls[t]
        pilot._fit({k: v for k, v in r.items() if k not in EXTRA}, key, control)
        require(EXTRA <= r.keys() and r["inputs"] == control["inputs"], (key, "216 input pairing"))
        if m == "local":
            for k in MATCH:
                require(r[k] == control[k], (key, "216 did not reproduce 211 scale", k))
        for digest, fields in (("pred", ("auc", "logloss")),
                               ("curve", ("valid", "rounds", "evaluated", "slope"))):
            values = tuple(r[k] for k in fields)
            require(seen.setdefault((t, digest, r[digest]), values) == values,
                    (key, "216 inconsistent hash", digest))
        v = {k: value for k, value in r.items() if k != "posterior"}
        v.update(common=_levels(r, key), panel=control["panel"])
        points[t, m] = v

    require(len(points) == 581, "216 expected 83 complete sets of seven paths")
    for (t, m), v in points.items():
        other = "prefix_" + m[5:] if m.startswith("free_") else m
        gap = v["logloss"] - points[t, other]["logloss"]
        delta = v["logloss"] - points[t, "local"]["logloss"]
        v.update(delta=delta, win=int(delta < -1e-12), vs_prefix=gap, better=int(gap < -1e-12))
    return points


def check216():
    controls = _registered()
    points = _points(controls, archive(216, 581))
    _table(216, "tasks", "task model", list(points.values()))
    means = []
    for panel in ("cap", "rest", "all"):
        tasks = [t for t, r in controls.items() if panel == "all" or r["panel"] == panel]
        for m in MODES:
            metrics = {k: mean(points[t, m][k] for t in tasks) for k in METRICS}
            means.append(dict(panel=panel, model=m, **metrics))
    _table(216, "means", "panel model", means)
    print("216 verified 83 exact 211 controls, 581 trajectories, 249 free/prefix pairs and 21 means.")


if __name__ == "__main__":
    check216()
