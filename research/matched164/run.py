"""164. Apply the same entropy budget to all three external methods."""
import json
from pathlib import Path
import time
from unittest.mock import patch

from research.stability163 import run as prev
from boostpaths.stable_duo import entropy_weights
import numpy as np
import pandas as pd


source, old, match = prev.source, prev.old, prev.match
OUT = Path("results/164")
SLACK = .0005
OURS = ("entropy", "stable")
METHODS = (*OURS, *match.LIBS)


def signature():
    cfg = prev.signature()
    if cfg != json.loads((prev.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed original controls")
    files = ("research/matched164/plan.md", "research/matched164/run.py",
             "results/163/protocol.json", "results/163/runs.jsonl")
    return dict(order=cfg["order"], slack=SLACK, seeds=list(old.SEEDS),
                files={p: source.hash_file(p) for p in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s, name) for t in panel["order"] for s in old.SEEDS for name in match.LIBS]


def train(name, seed, x, y, tr, val, cap):
    # Observe the six curves before the original, unchanged horizon selection.
    select = old.bench.path_weights
    selected = []

    def inspect(curves, n):
        rounds, weights = select(curves, n)
        selected.extend(float(v[length-1]) for v, length in zip(curves, rounds, strict=True))
        return rounds, weights

    with patch.object(old.bench, "path_weights", inspect):
        m, info = old.train(name, seed, x, y, tr, val, cap)
    if len(selected) != 6:
        raise ValueError("Missing validation scores")
    return m, info, selected


def fit(job):
    task, seed, name = job
    x, y, test, yt, tr, val, groups = prev.load(task)
    ref = prev.prior()[job]
    old.warm(name)
    start = time.process_time()
    m, info, loss = train(name, seed, x, y, tr, val, old.CAP)
    cpu = time.process_time()-start
    original = source.digest(m.decision_function(test))
    if any(ref[k] != v for k, v in info.items()) or original != ref["attribution"]["raw_hash"]:
        raise ValueError("Original library fit did not match")
    m.weights = entropy_weights(loss, SLACK)
    raw = m.decision_function(test)
    e = match.collect(task, match.SEEDS[old.SEEDS.index(seed)], name, m, x, y, test, groups)
    if old.bincheck(e, ref, name) or e["raw_hash"] != source.digest(raw):
        raise ValueError("Invalid explanation")
    e.update(seed=seed)
    return dict(task=task, seed=seed, model=name, cpu=cpu, original=original,
                path_losses=loss, weights=m.weights.tolist(), attribution=e,
                **old.bench.previous.metrics(raw, yt))


def tables(rows):
    past = prev.prior()
    new = {}
    tasks = json.loads((OUT/"protocol.json").read_bytes())["order"]
    for row in map(json.loads, (prev.OUT/"runs.jsonl").read_bytes().splitlines()):
        t, s = row["task"], row["seed"]
        for m in OURS:
            new[t, s, m] = {**past[t, s, "grid"], **row["updated"][m]}
    for key, row in zip(jobs(), rows, strict=True):
        t, s, m = key
        p = past[key]
        if (key != (row["task"], row["seed"], row["model"]) or row["original"] != p["attribution"]["raw_hash"]
                or old.bincheck(row["attribution"], p, m) or not 0 <= row["logloss"] < np.inf
                or not np.array_equal(entropy_weights(row["path_losses"], SLACK), row["weights"])):
            raise ValueError("Changed control")
        new[key] = {**p, **row}
    points = []
    for task in tasks:
        for name in METHODS:
            prior = old.combine([past[task, s, "grid" if name in OURS else name] for s in old.SEEDS])
            pair = [new[task, s, name] for s in old.SEEDS]
            current = old.combine(pair)
            points.append(dict(task=task, model=name,
                               **{k: current[k] for k in (*old.SCORES, *match.HARM)},
                               **{"change_"+k: current[k]-prior[k] for k in old.HARM},
                               paths=np.mean([1./np.sum(np.square(r["weights"])) for r in pair])))
    data = pd.DataFrame(points)
    reports = {}
    contrasts = []
    for tag in ("all", "without_fires"):
        view = (data if tag == "all" else data[~data.task.isin(("nfdb", "fpafod"))]).copy()
        view["rank"] = view.groupby("task").logloss.rank()
        reports["means" if tag == "all" else tag] = view.groupby("model", as_index=False).mean(numeric_only=True)
        if tag == "all":
            reports["tasks"] = view
        for metric, direction in old.HARM.items():
            wide = view.pivot(index="task", columns="model", values=metric)
            for name in OURS:
                for rival in match.LIBS:
                    d = (wide[name]-wide[rival])*direction
                    pred = metric == "logloss"
                    q = 1-.025/3 if pred else 1-.05/9
                    radius = old.t.ppf(q, len(d)-1)*d.sem()
                    limit = 0. if pred else .03
                    contrasts.append(dict(panel=tag, metric=metric, model=name, rival=rival, delta=d.mean(),
                                          low=d.mean()-radius if pred else np.nan, high=d.mean()+radius,
                                          passed=bool(d.mean()+radius < limit), wins=int(sum(d < -1e-12)),
                                          losses=int(sum(d > 1e-12))))
    return dict(**reports, effects=pd.DataFrame(contrasts))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
