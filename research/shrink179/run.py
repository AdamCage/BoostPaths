"""179. Factor validation entropy slack and sample-dependent leaf projection."""
from copy import deepcopy
import json
from pathlib import Path
import time

from research.subtree177 import repair
from research.medium178 import run as medium
from boostpaths.regularized_subtree import RegularizedSubtreeBoost, stabilize, tuning
import numpy as np
import pandas as pd

p = repair.p
source = p.source
OUT = Path("results/179")
METHODS = ("plain", "nested", "half")
TUNE = {"raw": (0., 0.), "mix": (1.5, 0.), "project": (0., .65), "both": (1.5, .65)}


def signature():
    cfg = repair.verified()
    files = ("research/shrink179/run.py", "research/shrink179/plan.md", "results/177/validation.json",
             "src/boostpaths/regularized_subtree.py", "src/boostpaths/consensus_fork.py",
             "results/177/runs.jsonl", "results/177/means.csv")
    return dict(order=cfg["order"], seeds=cfg["seeds"], tuning={k: list(v) for k, v in TUNE.items()},
                methods={m: RegularizedSubtreeBoost(**p.ARMS[m]).get_params() for m in METHODS},
                files={f: source.hash_file(f) for f in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s, m) for t in panel["order"] for s in p.SEEDS for m in METHODS]


def fit(job):
    t, s, m = job
    data, meta = p.inputs(t, s)
    x, y, _, _, tr, val, groups = data
    p.warm()
    start = time.process_time()
    model = p.SubtreeBoost(random_state=s, **p.ARMS[m]).fit(x, y, validation_indices=val)
    training = time.process_time()-start
    arms, timing = {}, {}
    for mode, pair in TUNE.items():
        name = m+"_"+mode
        a = deepcopy(model) if pair[1] else model
        start = time.process_time()
        stabilize(a, x, len(val), groups, *pair)
        cpu = training+time.process_time()-start
        stats = dict(**p.base.info(a), path_losses=a.validation_loss_.tolist(), gates=a.pruning_stats_.tolist(),
                     cutoff=a.threshold_, slack=a.slack_, shift=getattr(a, "rms_shift_", 0.),
                     drift=getattr(a, "mean_drift_", 0.))
        r = p.base.record(data, meta, p.SEEDS, (t, s, name), a, stats, cpu)
        timing[mode] = {k: r.pop(k) for k in ("cpu", "predict", "explain")}
        arms[mode] = r
    return dict(arms=arms, cpu=timing)


def tables(rows):
    old = {(r["task"], r["seed"], r["model"]): r
           for r in map(json.loads, (p.OUT/"runs.jsonl").read_bytes().splitlines())}
    records = {}
    for key, row in zip(jobs(), rows, strict=True):
        t, s, m = key
        original = old[key]
        for mode, pair in TUNE.items():
            name = m+"_"+mode
            r = dict(**row["arms"][mode], **row["cpu"][mode])
            meta = {k: original[k] for k in (*p.exp.SHARED, "n_valid", "n_inner", "split_hash")}
            p.check((t, s, name), r, meta)
            slack, cutoff = tuning(r["n_train"], r["n_valid"], .0005, *pair)
            if (r["slack"] != slack or r["cutoff"] != cutoff or abs(r["drift"]) > 1e-10
                    or any(r[k] != original[k] for k in ("rounds", "evaluated", "gates", "curves_hash", "path_losses"))
                    or not np.array_equal(medium.suite.entropy_weights(r["path_losses"], slack), r["weights"])
                    or mode == "raw" and r["attribution"]["raw_hash"] != original["attribution"]["raw_hash"]):
                raise ValueError("Invalid postprocessing")
            records[t, s, name] = r
    models = [m+"_"+b for m in METHODS for b in TUNE]
    order = json.loads((OUT/"protocol.json").read_bytes())["order"]
    df = pd.DataFrame([p.score([records[t, s, m] for s in p.SEEDS]) for m in models for t in order])
    df["rank"] = df.groupby("task").logloss.rank()
    contrasts = [(m+"_"+a, m+"_"+b) for m in METHODS for a, b in
                 (("mix", "raw"), ("project", "raw"), ("both", "mix"), ("both", "project"), ("both", "raw"))]
    contrasts += [(m+"_"+b, "plain_"+b) for b in TUNE for m in METHODS[1:]]
    return dict(tasks=df, means=df.groupby("model", as_index=False).mean(numeric_only=True),
                effects=pd.DataFrame(p.base.effects(df, "small", contrasts)))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
