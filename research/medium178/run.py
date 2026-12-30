"""178. Replicate 177 on the larger development sources."""
import json
from pathlib import Path

from research.subtree177 import run as pilot

ladder = pilot.prev.ladder
suite, source = ladder.suite, pilot.source
OUT = Path("results/178")


def signature():
    cfg = pilot.signature()
    if cfg != json.loads((pilot.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed original sources")
    files = ("research/medium178/run.py", "research/medium178/plan.md", "results/177/protocol.json",
             "results/173/protocol.json", "results/173/runs.jsonl")
    return dict(order=json.loads((ladder.OUT/"protocol.json").read_bytes())["order"],
                seeds=list(suite.SEEDS), methods=cfg["methods"], files={p: source.hash_file(p) for p in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s, m) for t in panel["order"] for s in suite.SEEDS for m in pilot.ARMS if m != "plain"]


def fit(job):
    t, s, m = job
    data, meta = suite.load(t)
    return pilot.measure(job, data, meta, suite.SEEDS, pilot.SubtreeBoost(random_state=s, **pilot.ARMS[m]))


def tables(rows):
    cfg = json.loads((suite.OUT/"protocol.json").read_bytes())
    records = {(r["task"], r["seed"], "plain"): dict(r, geometry=None, model="plain", gates=[[0.]*4]*6)
               for r in map(json.loads, (ladder.OUT/"runs.jsonl").read_bytes().splitlines()) if r["model"] == "ladder"}
    for key, r in zip(jobs(), rows, strict=True):
        records[key] = r
    for key, r in records.items():
        pilot.check(key, r, cfg["data"][key[0]])
    return pilot.report(records, json.loads((OUT/"protocol.json").read_bytes())["order"], suite.SEEDS, "medium")


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
