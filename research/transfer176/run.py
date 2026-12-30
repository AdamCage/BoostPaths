"""176. Transfer the unchanged ladder to the three-split repeated study 143."""
import gzip
import json
from pathlib import Path
import time

from research.confirm143 import bench as experiment
from research.ladder173 import run as ladder
from boostpaths.ladder_fork import LadderForkBoost
import numpy as np
import pandas as pd


source, base = ladder.source, ladder.base
OUT = Path("results/176")
MODELS = ("ladder", *experiment.METHODS)
METRICS = (*experiment.METRICS, *experiment.match.HARM)


def registration():
    return json.loads((experiment.ROOT/"protocol.json").read_bytes())


def signature():
    if ladder.signature() != json.loads((ladder.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed paths")
    cfg = registration()
    files = ("research/transfer176/plan.md", "research/transfer176/run.py", "results/173/protocol.json",
             "results/143/protocol.json", "results/143/runs.jsonl.gz", "research/confirm143/bench.py",
             "research/confirm143/panel.py", "research/confirm143/part_a.py", "research/confirm143/part_b.py")
    return dict(order=sorted(cfg["tasks"], key=lambda k: -cfg["rows"][k]), outers=list(experiment.OUTERS),
                models=list(MODELS), params=LadderForkBoost().get_params(), env=experiment.environment(),
                files={p: source.hash_file(p) for p in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, outer, s) for t in panel["order"] for outer in experiment.OUTERS for s in experiment.slots(outer)]


class Repeated(experiment.Average):
    def explain(self, x, *, reference, groups=None):
        rows = [m.explain(x, reference=reference, groups=groups) for m in self.components_]
        return float(np.mean([r[0] for r in rows])), np.mean([r[1] for r in rows], axis=0)


def fit(job):
    t, outer, seed = job
    cfg = registration()
    meta, data, _ = experiment.prepare(t, outer, t in cfg["categorical_tasks"])
    if meta != cfg["splits"][t][str(outer)]:
        raise ValueError("Changed data")
    x, y, test, yt, groups, splits = data
    base.warm()
    start = time.process_time()
    models = [LadderForkBoost(random_state=s).fit(x, y, validation_indices=splits[s][1])
              for s in experiment.seeds(seed)]
    model = Repeated(models)
    cpu = time.process_time()-start
    raw = model.decision_function(test)
    details = [dict(seed=s, **base.info(m), path_losses=m.validation_loss_.tolist(),
                    split_hash=experiment.digest(*splits[s]), raw_hash=experiment.digest(m.decision_function(test)))
               for s, m in zip(experiment.seeds(seed), models, strict=True)]
    i = experiment.slots(outer).index(seed)
    attribution = experiment.match.collect(t, experiment.match.SEEDS[i], "tail", model, x, y, test, groups)
    if base.old.bincheck(attribution, meta, "grid") or attribution["raw_hash"] != source.digest(raw):
        raise ValueError("Invalid grouped attribution")
    attribution.update(seed=seed, method="ladder")
    return dict(**{k: meta[k] for k in experiment.SHARED}, seed=seed, model="ladder", cpu=cpu,
                attribution=attribution, components=details, **experiment.previous.metrics(raw, yt))


def tables(rows):
    cfg = registration()
    with gzip.open(experiment.ROOT/"runs.jsonl.gz", "rb") as f:
        by_key = {(r["task"], r["outer"], r["seed"], r["model"]): dict(r, attribution=r["explain"])
                  for r in map(json.loads, f)}
    for key, r in zip(jobs(), rows, strict=True):
        t, outer, seed = key
        meta = cfg["splits"][t][str(outer)]
        if (any(r[k] != meta[k] for k in experiment.SHARED) or r["seed"] != seed
                or base.old.bincheck(r["attribution"], meta, "grid")
                or any(c["seed"] != s or c["split_hash"] != meta["splits"][str(s)]
                       or not np.array_equal(ladder.suite.entropy_weights(c["path_losses"], .0005), c["weights"])
                       for c, s in zip(r["components"], experiment.seeds(seed), strict=True))):
            raise ValueError("Changed split or validation")
        by_key[*key, "ladder"] = r
    points = []
    for t in cfg["tasks"]:
        for outer in experiment.OUTERS:
            for name in MODELS:
                pair = [by_key[t, outer, s, name] for s in experiment.slots(outer)]
                audit = experiment.match.pair(*(dict(r, explain=r["attribution"],
                                    model=name if name in experiment.LIBS else "tail") for r in pair))
                points.append(dict(task=t, outer=outer, model=name,
                                   **{k: np.mean([r[k] for r in pair]) for k in (*experiment.METRICS, "cpu")},
                                   **{k: audit[k] for k in experiment.match.HARM}))
    frame = pd.DataFrame(points)
    tasks = frame.groupby(["task", "model"], as_index=False).mean(numeric_only=True).drop(columns="outer")
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    means = tasks.groupby("model", as_index=False).mean(numeric_only=True)
    effects = base.effects(tasks, "small", [("ladder", m) for m in experiment.METHODS])
    return dict(splits=frame, tasks=tasks, means=means, effects=pd.DataFrame(effects))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
