"""One study-wide lock covering all fitting decisions, including categorical baselines."""
import json
from research.capped246.ledger import (
    CAP, LIBS, ROOT, encode, hash_file, path_hash, read, require, save,
)
from research.loom257 import ledger as old

OUT = ROOT / "results/258"
CACHE = ROOT / "outputs/carte258"
SOURCES = OUT / "sources.json"
PLAN = OUT / "protocol.json"
TRIALS = OUT / "validation.jsonl"
LOCK = OUT / "decisions.json"
FITS = OUT / "evaluations.jsonl"
MODES = ("loom", *LIBS, "solo", "detached", "targets", *("rank_"+m for m in LIBS))
TASKS = ("michelin", "roger_ebert", "us_accidents_severity", "whisky", "zomato")
FILES = (*old.FILES, "research/loom257/native.py", "research/energy255/ledger.py",
         "research/energy255/tables.py", "research/canopy243/race.py", "research/hybrid071/baselines.py",
         "src/boostpaths/capped_paths/joint.py", "results/258/sources.json",
         *(f"research/carte258/{s}" for s in ("plan.md", "prepare.py", "ledger.py", "run.py",
                                              "native_shap.py", "measure.py", "tables.py")))


def plan():
    doc = json.loads(PLAN.read_bytes())
    require(doc["files"] == {p: hash_file(p) for p in FILES}, "Protocol code changed")
    meta = doc["meta"]
    require(tuple(meta) == TASKS and all(len(v) == 3 for v in meta.values()), "Cohort")
    require(meta == json.loads(SOURCES.read_bytes())["meta"], "Changed source metadata")
    for folds in meta.values():
        for info in folds:
            p = info["width"]
            require(2 <= p <= 10 and info["groups_x"] == list(range(p)) and info["cats"]
                    and set(info["cats"]) <= set(info["groups_x"])
                    and len(info["fields"]) == p and len(info["n"]) == 3
                    and min(info["n"]) >= 32 and len(info["sha256"]) == 3, "Design dimensions")
    return doc


def keys():
    return [(t, j, m) for t in TASKS for j in range(3) for m in MODES]


def validate(row, grid):
    t, j, m = row["key"]
    old.validate(dict(row, key=[t, j, m.removeprefix("rank_")]), grid)


def decisions(doc, trials):
    require(list(trials) == keys(), "Search coverage")
    choices = {}
    for (t, j, m), row in trials.items():
        validate(row, doc["grid"][t][j][m])
        best = min(range(6), key=lambda i: row["paths"][i]["best"])
        choices.setdefault(t, [{}, {}, {}])[j][m] = dict(first=[0], mean=list(range(6)), best=[best])
    return dict(plan=hash_file(PLAN), trials=hash_file(TRIALS), choices=choices)
