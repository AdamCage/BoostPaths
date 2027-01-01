"""Study 261. Portable fit and replay ledger."""
import json

from research.capped246.ledger import (
    CAP, LIBS, ROOT, hash_file, encode, require, save, read,
)

OUT = ROOT / "results/261"
CACHE = ROOT / "outputs/strand261"
OLD = ROOT / "results/260"
PLAN = OUT / "protocol.json"
LOCK = OUT / "lock.json"
FIT = OUT / "validation.jsonl"
EVAL = OUT / "evaluations.jsonl"
REPLAY = OUT / "replay.json"
METHODS = ("strand", "tree", "single", "diagonal")
PREVIOUS = (*LIBS, "crest", "loss", "scale", "base", "old_sieve")
SEED = 257011


def design():
    frozen = json.loads((OLD/"protocol.json").read_bytes())
    require(hash_file(OLD/"protocol.json") ==
            "874c6865d84498328fddd230f2a9e1a6dc08d089c5980c829e3be6dd20e8d4b6",
            "Wrong parent protocol")
    require(all(hash_file(f) == val for f, val in frozen["files"].items()), "Parent source changed")
    files = sorted({*frozen["files"],
        *(f"src/boostpaths/strand_paths/{m}.py" for m in
          ("__init__", "moments", "solver", "atlas", "trees", "model")),
        *(f"research/strand261/{s}" for s in ("ledger.py", "run.py", "plan.md")),
        *(f"research/crest260/{s}.py" for s in ("run", "tables", "checks", "effects")),
        *(f"results/260/{f}" for f in ("protocol.json", "lock.json", "runner.json",
          "native_validation.jsonl", "native_evaluations.jsonl", "native_replay.json",
          "crest_validation.jsonl", "crest_evaluations.jsonl", "crest_replay.json"))})
    grid = frozen["grid"]["amazon"][0]["crest"]
    for folds in frozen["grid"].values():
        require(all(f["crest"] == grid for f in folds), "Expected common parent grid")
    for v in grid:
        v["min_leaf"] = 3
    return dict(methods=list(METHODS), seed=SEED, grid=grid, files={f: hash_file(f) for f in files})


def plan():
    doc = json.loads(PLAN.read_bytes())
    require(doc == design(), "Registered implementation or protocol changed")
    return json.loads((OLD/"protocol.json").read_bytes())["meta"]


def keys(meta):
    return [(t, j) for t in sorted(meta) for j in range(3)]


def receipt():
    return dict(protocol=hash_file(PLAN), validation=hash_file(FIT))


def locked():
    require(LOCK.read_bytes() == encode(receipt()), "Validation decisions changed")
    return plan()
