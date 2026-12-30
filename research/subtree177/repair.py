"""Correction to the 177 validator only. The fit function and initial protocol are unchanged."""
import json
from pathlib import Path
import sys

from . import run as p

LOCK = p.OUT/"validation.json"


def signature():
    cfg = p.signature()
    if cfg != json.loads((p.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed original sources")
    return {f: p.source.hash_file(f) for f in ("research/subtree177/repair.py", "results/177/protocol.json")}


def tables(rows):
    past = {(r["task"], r["seed"]): r
            for r in map(json.loads, (p.prev.OUT/"runs.jsonl").read_bytes().splitlines()) if r["outer"] == p.OUTER}
    records = {}
    for key, r in zip(p.jobs(), rows, strict=True):
        t, s, m = key
        old = past[t, s]
        ref = old["components"][0]
        meta = {k: old[k] for k in p.exp.SHARED}
        meta["split_hash"] = ref["split_hash"]
        p.check(key, r, meta)
        if m == "plain" and (r["attribution"]["raw_hash"] != ref["raw_hash"]
                              or any(r[k] != ref[k] for k in ("rounds", "weights", "curves_hash",
                                                             "evaluated", "path_losses"))):
            raise ValueError("Baseline mismatch")
        records[key] = r
    return p.report(records, json.loads((p.OUT/"protocol.json").read_bytes())["order"], p.SEEDS, "small")


def verified():
    sig = signature()
    if sig != json.loads(LOCK.read_bytes()):
        raise ValueError("Changed validator")
    return json.loads((p.OUT/"protocol.json").read_bytes())


if __name__ == "__main__":
    if sys.argv[1:] == ["--freeze"]:
        with LOCK.open("xb") as f:
            f.write(p.source.encode(signature()))
    else:
        p.source.run(p.OUT, verified, p.jobs, p.fit, tables)
