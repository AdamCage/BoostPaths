"""Preserve original ladder label in 173, remap it also inside the imported explanation."""
import json
import sys
from . import run as p

LOCK = p.OUT/"validation.json"


def signature():
    cfg = p.signature()
    if cfg != json.loads((p.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed original sources")
    return {f: p.source.hash_file(f) for f in ("research/medium178/repair.py", "results/178/protocol.json")}


def tables(rows):
    cfg = json.loads((p.suite.OUT/"protocol.json").read_bytes())
    records = {}
    for r in map(json.loads, (p.ladder.OUT/"runs.jsonl").read_bytes().splitlines()):
        if r["model"] == "ladder":
            if r["attribution"]["method"] != "ladder":
                raise ValueError("Invalid source")
            r["attribution"]["method"] = "plain"
            records[r["task"], r["seed"], "plain"] = dict(r, geometry=None, model="plain", gates=[[0.]*4]*6)
    for key, r in zip(p.jobs(), rows, strict=True):
        records[key] = r
    for key, r in records.items():
        p.pilot.check(key, r, cfg["data"][key[0]])
    return p.pilot.report(records, json.loads((p.OUT/"protocol.json").read_bytes())["order"], p.suite.SEEDS, "medium")


def verified():
    if signature() != json.loads(LOCK.read_bytes()):
        raise ValueError("Changed validator")
    return json.loads((p.OUT/"protocol.json").read_bytes())


if __name__ == "__main__":
    if sys.argv[1:] == ["--freeze"]:
        with LOCK.open("xb") as f:
            f.write(p.source.encode(signature()))
    else:
        p.source.run(p.OUT, verified, p.jobs, p.fit, tables)
