"""An immutable local record of the design, fits and replay, using only the standard library."""
import json
from research.external263 import ledger as prev
from research.capped246.ledger import ROOT, LIBS, read, encode, save, hash_file, require, CAP

OUT = ROOT/"results/264"
CACHE = ROOT/"outputs/cohort264"
PLAN = OUT/"protocol.json"
LOCK = OUT/"lock.json"
FIT = OUT/"validation.jsonl"
EVAL = OUT/"evaluations.jsonl"
REPLAY = OUT/"replay.json"
PARENT = "7c97a2829a993e85e4f24595def8f1e404d3fd0eb2877977ee57b5aa9f327d0e"
ACTIVE = ("circor", "mice", "musk", "parkinson")
VARIABLE = ("circor", "musk")
SPECS = {"cohort": ("local", True), "global": ("global", True), "row_local": ("local", False),
         "balanced": ("none", True), "replica": ("none", False)}
PRIMARY = ("cohort", *LIBS)
METHODS = (*PRIMARY, "weave", "balanced", "global", "row_local", "bare", "weave_bare",
           *("row_"+m for m in LIBS))


def keys(meta):
    def methods(task):
        if task in VARIABLE:
            return (*SPECS, *LIBS)
        if task in ACTIVE:
            return ("cohort", "global", "replica")
        return ("cohort",)
    return [(t, j, m) for t in sorted(meta) for j in range(len(meta[t])) for m in methods(t)]


def design():
    require(hash_file(prev.PLAN) == PARENT and
            hash_file(prev.EVAL) == "01fa73adaadbda056da62b7447f4b4f7402bd09b3c25bc5448401f76f35dcda5" and
            hash_file(prev.FIT) == "0b5ae992f6b0c22a395a6b4d5388d3f449d1ae490d22f5562fc70aef87376fa6", "Parent")
    old = prev.locked()
    paths = ["results/263/"+f for f in ("protocol.json", "lock.json", "validation.jsonl", "evaluations.jsonl")]
    paths.extend("research/cohort264/"+f for f in ("plan.md", "ledger.py", "run.py", "native.py"))
    paths.extend("src/boostpaths/cohort_paths/"+f for f in
                 ("kernel.py", "model.py", "calibration.py", "__init__.py"))
    files = {**old["files"], **{f: hash_file(f) for f in paths}}
    grid = {}
    for task, j, m in keys(old["meta"]):
        source = old["grid"][task][j]
        if m in SPECS:
            adj, balance = SPECS[m]
            settings = [dict(g, adjustment=adj, balance=balance) for g in source["weave"]]
        else:
            settings = source[m]
        grid.setdefault(task, {}).setdefault(str(j), {})[m] = settings
    return dict(meta=old["meta"], files=files, grid=grid, methods=list(METHODS))


def planned():
    doc = json.loads(PLAN.read_bytes())
    require(doc == design() and len(keys(doc["meta"])) == 75, "Protocol mismatch")
    return doc


def receipt():
    return dict(protocol=hash_file(PLAN), validation=hash_file(FIT))


def locked():
    require(LOCK.read_bytes() == encode(receipt()), "Validation changed")
    return planned()
