"""Study 260. Portable registration and selection records."""
import json

from research.capped246.ledger import (
    CAP, LIBS, ROOT, encode, hash_file, path_hash, read, require, save,
)

OUT = ROOT / "results/260"
CACHE = ROOT / "outputs/crest260"
PLAN = OUT/"protocol.json"
LOCK = OUT/"lock.json"
OLD = ROOT/"results/259"
POLICIES = ("crest", "loss", "scale", "base")
SEED = 257011


def validation(arm):
    return OUT/(arm+"_validation.jsonl")


def plan():
    doc = json.loads(PLAN.read_bytes())
    require(all(hash_file(f) == val for f, val in doc["files"].items()), "Protocol drift")
    require(doc["meta"] == json.loads((OLD/"sources.json").read_bytes())["meta"], "Roles changed")
    return doc


def keys(doc, arm):
    methods = LIBS if arm == "native" else ("crest",)
    return [(t, j, m) for t in sorted(doc["meta"]) for j in range(3) for m in methods]


def receipt():
    return dict(plan=hash_file(PLAN), **{arm: hash_file(validation(arm)) for arm in ("native", "crest")})


def verify_lock():
    require(encode(receipt()) == LOCK.read_bytes(), "Validation lock mismatch")
    return plan()
