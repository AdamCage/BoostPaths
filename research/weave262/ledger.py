"""Study 262. Portable fit and replay ledger."""
import json

from research.capped246.ledger import (
    CAP, LIBS, ROOT, hash_file, encode, require, save, read,
)

OUT = ROOT / "results/262"
CACHE = ROOT / "outputs/weave262"
OLD = ROOT / "results/260"
PLAN = OUT / "protocol.json"
LOCK = OUT / "lock.json"
FIT = OUT / "validation.jsonl"
EVAL = OUT / "evaluations.jsonl"
REPLAY = OUT / "replay.json"
PARENT = ROOT / "results/261"
ARMS = {"weave": (.45, True), "defer": (0., True), "shrink": (.45, False)}
METHODS = ("weave", "bare", "defer", "shrink")
PREVIOUS = ("strand", "tree", *LIBS, "loss", "crest")
SEED = 257011


def design():
    frozen = json.loads((PARENT/"protocol.json").read_bytes())
    require(hash_file(PARENT/"protocol.json") ==
            "e3f99809f254a7ff164dc7e03d53ec4440fe93dd59816b99006682475cd889d0",
            "Wrong parent protocol")
    require(all(hash_file(f) == val for f, val in frozen["files"].items()), "Parent source changed")
    files = sorted({*frozen["files"], "results/262/pilot.csv",
        *(f"src/boostpaths/weave_paths/{m}.py" for m in ("__init__", "kernel", "model")),
        *(f"research/weave262/{s}" for s in ("ledger.py", "run.py", "plan.md", "pilot.py")),
        *(f"research/strand261/{s}.py" for s in ("checks", "tables")),
        *(f"results/261/{f}" for f in ("protocol.json", "lock.json", "evaluations.jsonl",
          "validation.jsonl", "replay.json", "analysis.json"))})
    grid = {}
    for arm, (kappa, defer) in ARMS.items():
        grid[arm] = [dict(kappa=kappa if v["max_depth"] == 8 else 0., defer=defer,
                          **{k: x for k, x in v.items() if k not in ("coupled", "max_pairs", "pair_targets")})
                     for v in frozen["grid"]]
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
