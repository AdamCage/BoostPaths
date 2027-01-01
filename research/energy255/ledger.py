"""Protocol and prefix decisions. Only standard library dependencies."""
import json
from itertools import accumulate

from research.capped246.ledger import (
    CAP, LIBS, ROOT, encode, hash_file, path_hash, read, require, save,
)

OUT = ROOT / "results/255"
PLAN = OUT / "protocol.json"
TRIALS = OUT / "validation.jsonl"
LOCK = OUT / "decisions.json"
FITS = OUT / "evaluations.jsonl"
CORE = ("energy", *LIBS)
FULL = (*CORE, "subspace")
MODES = (*FULL, "axis", "dense", "fee", "fresh")
FILES = (
    "env/regularization/uv.lock", "research/energy255/plan.md",
    *(f"research/energy255/{f}.py" for f in ("data", "ledger", "run")),
    *(f"src/boostpaths/energy_paths/{f}.py" for f in ("__init__", "kernel", "model")),
    *(f"src/boostpaths/{f}.py" for f in ("direction_kernel", "canopy_paths/model",
      "canopy_paths/kernel", "canopy_paths/explain", "shared_paths/kernel", "pooled_paths/kernel")),
    *(f"research/{f}.py" for f in ("gate252/arena", "shared249/search", "cpu202/search",
      "capped246/libraries", "capped246/ledger", "capped246/data", "guarded247/search",
      "guarded247/groups", "guarded247/audit", "horizon244/trees", "external101/run")),
)


def plan():
    doc = json.loads(PLAN.read_bytes())
    require(doc["files"] == {p: hash_file(p) for p in FILES}, "Protocol code changed")
    require(len(doc["meta"]) == 18 and all(len(v) == 3 for v in doc["meta"].values()), "Cohort")
    return doc


def keys(doc):
    return [(t, j, m) for t in sorted(doc["meta"]) for j in range(3) for m in MODES]


def validate(row, grid):
    parts = row["paths"]
    m = row["key"][2]
    require(len(parts) == len(grid) == (6 if m in FULL else 1), "Incomplete search")
    for r, p in zip(parts, grid, strict=True):
        curve = r["curve"]
        require(r["params"] == p and len(curve) > 0 and path_hash(curve) == r["hash"], "Trajectory")
        best = 0
        for i, loss in enumerate(curve):
            require(0. <= loss < float("inf") and i-best <= 50, "Loss or patience")
            if loss < curve[best]:
                best = i
        require(len(curve) == min(CAP, best+51) and r["best"] == curve[best]
                and abs(r["checked"]-curve[best]) < 2.e-5 and len(r["digest"]) == 64
                and r["rounds"] == best+1 and 1 <= r["kept"] <= best+1
                and (r["kept"] == best+1 or m == "lightgbm"), "Validation prefix")
    for times in row["clocks"]:
        require(len(times) == len(parts) and all(type(x) is int and x >= 0 for x in times), "CPU")


def costs(row):
    return [max(pair) for pair in zip(*(accumulate(v) for v in row["clocks"]), strict=True)]


def choose(rows):
    cap = max(costs(rows[m])[1] for m in CORE)
    modes = {}
    for m in MODES:
        r = rows[m]
        rules = {"first": [0]}
        if m in FULL:
            rules["mean"] = list(range(6))
            rules["best"] = [min(range(6), key=lambda i: r["paths"][i]["best"])]
        if m in CORE:
            count = sum(x <= cap for x in costs(r))
            rules["cpu"] = list(range(count))
            rules["cpu_best"] = [min(range(count), key=lambda i: r["paths"][i]["best"])]
        modes[m] = rules
    return dict(cap=cap, modes=modes)


def decisions(doc, trials):
    require(list(trials) == keys(doc), "Search coverage")
    for (t, j, m), row in trials.items():
        validate(row, doc["grid"][t][j][m])
        require(len(row["clocks"]) == 2, "Two clock runs")
    choices = {t: [choose({m: trials[t, j, m] for m in MODES}) for j in range(3)]
               for t in doc["meta"]}
    return dict(plan=hash_file(PLAN), trials=hash_file(TRIALS), choices=choices)
