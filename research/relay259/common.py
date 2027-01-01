"""Shared file layout and validation of the two independently locked searches."""
import json
from research.capped246.ledger import (
    CAP, LIBS, ROOT, encode, hash_file, path_hash, read, require, save,
)
from research.carte258 import ledger as prev

OUT = ROOT / "results/259"
CACHE = ROOT / "outputs/relay259"
SOURCES = OUT / "sources.json"
CORE = ("sieve", "main", "loose", "solo", "loom")
FILES = (*prev.FILES, "research/carte258/plan.md", "research/relay259/data.py",
         "research/relay259/common.py", "results/259/sources.json")


def location(arm, filename):
    require(arm in ("libraries", "sieve"), "Unknown arm")
    return OUT/(arm+"_"+filename)


def plan(arm):
    doc = json.loads(location(arm, "protocol.json").read_bytes())
    require(doc["files"] == {p: hash_file(p) for p in doc["files"]}, "Code changed")
    meta = doc["meta"]
    require(meta == json.loads(SOURCES.read_bytes())["meta"] and len(meta) == 23
            and all(len(v) == 3 for v in meta.values()), "Source coverage")
    return doc


def keys(doc):
    return [(t, j, m) for t in sorted(doc["meta"]) for j in range(3) for m in doc["modes"]]


def choice(row, grid):
    prev.validate(row, grid)
    return dict(first=[0], mean=list(range(6)),
                best=[min(range(6), key=lambda i: row["paths"][i]["best"])])


def decisions(arm, doc, trials):
    require(list(trials) == keys(doc), "Incomplete search")
    records = {t: [{m: choice(trials[t, j, m], grid[m]) for m in doc["modes"]}
                   for j, grid in enumerate(folds)] for t, folds in doc["grid"].items()}
    return dict(choices=records, plan=hash_file(location(arm, "protocol.json")),
                validation=hash_file(location(arm, "validation.jsonl")))


def locked(arm):
    doc = plan(arm)
    trials = read(location(arm, "validation.jsonl"))
    lock = decisions(arm, doc, trials)
    require(encode(lock) == location(arm, "decisions.json").read_bytes(), "Lock mismatch")
    return doc, trials, lock
