"""Study 265. Portable fit and replay ledger."""
import json

from research.capped246.ledger import (
    CAP, LIBS, ROOT, hash_file, encode, require, save, read,
)

OUT = ROOT / "results/265"
CACHE = ROOT / "outputs/profile265"
OLD = ROOT / "results/260"
PLAN = OUT / "protocol.json"
LOCK = OUT / "lock.json"
FIT = OUT / "validation.jsonl"
EVAL = OUT / "evaluations.jsonl"
REPLAY = OUT / "replay.json"
PARENT = ROOT / "results/262"
ARMS = ("profile", "residual", "after")
METHODS = (*ARMS, "late", "bare")
PREVIOUS = ("weave", "defer", "strand", *LIBS)
SEED = 257011


def design():
    frozen = json.loads((PARENT/"protocol.json").read_bytes())
    require(hash_file(PARENT/"protocol.json") ==
            "f11792b560adfb0c5a61beb7a6a4571c0c1a411403f0c37d986e5297ba04ca8e",
            "Wrong parent protocol")
    require(all(hash_file(f) == val for f, val in frozen["files"].items()), "Parent source changed")
    files = sorted({*frozen["files"],
        *(f"src/boostpaths/profile_paths/{m}.py" for m in ("__init__", "kernel", "offset", "model")),
        *(f"research/profile265/{s}" for s in ("ledger.py", "run.py", "plan.md")),
        *(f"research/weave262/{s}.py" for s in ("checks", "tables")),
        *(f"results/262/{f}" for f in ("protocol.json", "lock.json", "evaluations.jsonl",
          "validation.jsonl", "replay.json", "analysis.json", "folds.csv", "games.csv", "resources.csv"))})
    grid = {}
    for arm in ARMS:
        grid[arm] = [dict(strategy=arm, ridge=4.,
                          **{k: x for k, x in v.items() if k not in ("kappa", "defer")})
                     for v in frozen["grid"]["weave"]]
    return dict(methods=list(METHODS), seed=SEED, grid=grid, files={f: hash_file(f) for f in files})


def plan():
    doc = json.loads(PLAN.read_bytes())
    require(doc == design(), "Registered implementation or protocol changed")
    return json.loads((OLD/"protocol.json").read_bytes())["meta"]


def keys(meta):
    return [(t, j, a) for t in sorted(meta) for j in range(3) for a in ARMS]


def receipt():
    return dict(protocol=hash_file(PLAN), validation=hash_file(FIT))


def locked():
    require(LOCK.read_bytes() == encode(receipt()), "Validation decisions changed")
    return plan()
