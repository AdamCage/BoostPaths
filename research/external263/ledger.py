"""Study 263: evidence needed to freeze an external-panel comparison."""
import json

from research.capped246.ledger import (
    CAP, LIBS, ROOT, hash_file, encode, require, save, read,
)

OUT = ROOT / "results/263"
CACHE = ROOT / "outputs/external263"
PLAN = OUT / "protocol.json"
SOURCES = OUT / "sources.json"
LOCK = OUT / "lock.json"
FIT = OUT / "validation.jsonl"
EVAL = OUT / "evaluations.jsonl"
REPLAY = OUT / "replay.json"
PARENT = ROOT / "results/262/protocol.json"
SEED = 257011
TEMPORAL = ("gas", "shelter", "ttc")
GROUPED = ("circor", "icu", "mice", "musk", "parkinson", "trans")
PRIMARY = ("weave", *LIBS)
ARMS = (*PRIMARY, "strand")
METHODS = (*ARMS, "bare", "tree", *("plain_"+m for m in LIBS))


def keys(meta):
    return [(t, j, m) for t in sorted(meta) for j in range(len(meta[t])) for m in ARMS]


def files():
    require(hash_file(PARENT) == "f11792b560adfb0c5a61beb7a6a4571c0c1a411403f0c37d986e5297ba04ca8e",
            "Wrong parent protocol")
    parent = json.loads(PARENT.read_bytes())
    frozen = {f: h for f, h in parent["files"].items() if f.endswith((".py", ".lock"))}
    require(all(hash_file(f) == val for f, val in frozen.items()), "Earlier implementation drift")
    current = ["results/262/protocol.json", "results/261/protocol.json", "results/263/sources.json",
               "research/weave262/run.py", "research/weave262/ledger.py",
               *(f"research/external263/{f}" for f in ("registry.json", "loaders.py", "data.py", "units.py",
                 "ledger.py", "native.py", "run.py", "plan.md"))]
    return {**frozen, **{f: hash_file(f) for f in current}}


def plan():
    doc = json.loads(PLAN.read_bytes())
    meta = doc["meta"]
    require(doc["files"] == files() and meta == json.loads(SOURCES.read_bytes())["meta"],
            "Protocol files changed")
    require(set(meta) == set(TEMPORAL+GROUPED) and all(len(v) == (1 if t in TEMPORAL else 3)
            for t, v in meta.items()) and doc["arms"] == list(ARMS), "Unexpected roster")
    return doc


def receipt():
    return dict(protocol=hash_file(PLAN), validation=hash_file(FIT))


def locked():
    require(LOCK.read_bytes() == encode(receipt()), "Validation decisions changed")
    return plan()
