"""Protocol and prefix decisions. Only standard library dependencies."""
import json
from research.energy255 import ledger as previous

from research.capped246.ledger import (
    CAP, LIBS, ROOT, encode, hash_file, path_hash, read, require, save,
)

OUT = ROOT / "results/256"
PLAN = OUT / "protocol.json"
TRIALS = OUT / "validation.jsonl"
LOCK = OUT / "decisions.json"
FITS = OUT / "evaluations.jsonl"
MODES = ("offset", *LIBS, "smooth", "encoded", "cold", "hard", "bare")
FILES = (*previous.FILES, "research/offset256/plan.md",
         *(f"research/offset256/{p}.py" for p in ("data", "ledger", "run")),
         *(f"src/boostpaths/offset_paths/{p}.py" for p in ("__init__", "encoding", "model", "ensemble")),
         "src/boostpaths/energy_paths/ensemble.py", "research/energy255/native.py")


def plan():
    doc = json.loads(PLAN.read_bytes())
    require(doc["files"] == {p: hash_file(p) for p in FILES}, "Protocol code changed")
    require(len(doc["meta"]) == 18 and all(len(v) == 3 for v in doc["meta"].values()), "Cohort")
    return doc


def keys(doc):
    return [(t, j, m) for t in sorted(doc["meta"]) for j in range(3) for m in MODES]


def validate(row, grid):
    t, j, m = row["key"]
    previous.validate(dict(row, key=[t, j, m if m in LIBS else "energy"]), grid)
    require(len(row["clocks"]) == 1, "Clock coverage")


def choose(rows):
    modes = {}
    for m in MODES:
        paths = rows[m]["paths"]
        best = min(range(6), key=lambda i: paths[i]["best"])
        modes[m] = dict(first=[0], mean=list(range(6)), best=[best])
    return dict(modes=modes)


def decisions(doc, trials):
    require(list(trials) == keys(doc), "Search coverage")
    for (t, j, m), row in trials.items():
        validate(row, doc["grid"][t][j][m])
    choices = {t: [choose({m: trials[t, j, m] for m in MODES}) for j in range(3)]
               for t in doc["meta"]}
    return dict(plan=hash_file(PLAN), trials=hash_file(TRIALS), choices=choices)
