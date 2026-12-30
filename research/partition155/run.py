"""155. Cross-scored multiway trees against six-path binary and library controls."""
import gc
import json
from pathlib import Path
import subprocess
import sys

from research.million151 import run as million
from research.joint115 import run as source
from boostpaths.partition_table import PartitionTableBoost, PATHS
import numpy as np
import pandas as pd


OUT = Path("results/155")
ARMS = ("mixed", "single", "pooled")
METHODS = (*ARMS, *million.METHODS)
OLD = million.old
LIMIT = million.LIMIT
SPECIAL = "mobility"


def reference():
    return {r["model"]: r for r in OLD.race.read(million.OUT/"runs.jsonl")}


def signature():
    cfg, stamp = OLD.locked(False)
    if million.signature() != json.loads((million.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed million-row benchmark")
    files = ("research/partition155/plan.md", "research/partition155/run.py", "src/boostpaths/partition_table.py",
             "research/joint115/run.py", "results/151/protocol.json", "results/151/runs.jsonl")
    return dict(order=[SPECIAL, *cfg["order"]], methods=list(METHODS), settings=list(map(list, PATHS)),
                early=stamp, limit=LIMIT, defaults=PartitionTableBoost().get_params(),
                files={p: source.hash_file(p) for p in files})


def jobs():
    tasks = json.loads((OUT/"protocol.json").read_bytes())["order"]
    return [(t, name) for t in tasks for name in (ARMS if t == SPECIAL else METHODS)]


def train(name, x, y, tr, val, cap, seed):
    if name not in ARMS:
        if name == "streamed":
            model = million.StreamedTableBoost(n_estimators=cap, random_state=seed).fit(x, y, validation_indices=val)
        else:
            with million.patch.object(million.bench.baselines, "MAX_ROUNDS", cap):
                return million.bench.fit(name, x, y, tr, val, seed)
    else:
        model = PartitionTableBoost(n_estimators=cap, selection=name, random_state=seed)
        model.fit(x, y, validation_indices=val)
    return model, dict(weights=model.weights_.tolist(), rounds=model.rounds_.tolist(),
                       evaluated=list(map(len, model.validation_curves_)), curves_hash=OLD.digest(*model.validation_curves_))


def measure(t, name):
    seed = million.SEED if t == SPECIAL else OLD.SEED
    toy = np.random.default_rng(42).standard_normal((300, 16))
    warm, _ = train(name, toy, np.arange(300) % 2, np.arange(60, 300), np.arange(60), 3, seed)
    warm.decision_function(toy[:8])
    if name not in OLD.LIBS:
        warm.explain(toy[:4])
    del warm, toy
    if t == SPECIAL:
        x, y, test, yt, tr, val = million.panel.load()
    else:
        x, y, test, yt, tr, val = OLD.race.inputs(t, OLD.locked(False)[0]["data"][t])
    gc.collect()
    (m, info), sec, _ = million.TIMED(train, name, x, y, tr, val, LIMIT, seed)
    peak = OLD.large.peak_mib()
    raw, pred, _ = million.TIMED(m.decision_function, test)
    result = dict(task=t, model=name, **info, **million.bench.previous.metrics(raw, yt), raw_hash=OLD.digest(raw),
                  rss=peak, cpu=sec, predict=pred, design=OLD.digest(x, y, test, yt, tr, val))
    if name not in OLD.LIBS:
        (base, phi), cost, _ = million.TIMED(m.explain, test[:8], reference=x[0], groups=np.arange(x.shape[1]))
        result.update(error=float(abs(base+phi.sum(1)-raw[:8]).max()), phi_hash=OLD.digest(phi), explain=cost)
    if name in ARMS:
        tabs = [table for _, _, _, tables in m.estimators_ for table in tables]
        result.update(joint=sum(t.widths[:1] == (2,) for t in tabs),
                      continued=sum(t.widths[:1] == (2,) and len(t.widths) > 1 for t in tabs),
                      cells=sum(len(t.values) for t in tabs), nonconstant=sum(bool(t.widths) for t in tabs))
    return result


def fit(job):
    p = subprocess.run([sys.executable, "-m", "research.partition155.run", "--task", *job],
                       capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode:
        raise RuntimeError(f"{job} failed {p.stderr[-2000:]}")
    print(*job, flush=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


def tables(rows):
    results, details, designs = [], [], {}
    for job, r in zip(jobs(), rows, strict=True):
        t, name = job
        count = sum(r["rounds"])
        if ((t, name) != (r["task"], r["model"]) or r["evaluated"] != [LIMIT]*6
                or not 1 <= min(r["rounds"]) <= max(r["rounds"]) <= LIMIT
                or abs(sum(r["weights"])-1) > 1e-10 or designs.setdefault(t, r["design"]) != r["design"]
                or not 0 <= r["logloss"] < np.inf or not 0 <= r.get("error", 0.) < 1e-8):
            raise ValueError("Changed design or bad model")
        results.append(dict(task=t, model=name, steps=count, peak=r["rss"], fit=r["cpu"], predict=r["predict"],
                            **{k: r[k] for k in ("logloss", "brier", "auc")}))
        if name in ARMS:
            if not (0 <= r["continued"] <= r["joint"] <= r["nonconstant"] <= count
                    and (name != "single" or r["joint"] == 0) and count <= r["cells"] <= count*4096):
                raise ValueError("Invalid table count")
            details.append(dict(task=t, model=name, steps=count,
                                **{k: r[k] for k in ("joint", "continued", "nonconstant", "cells", "error", "explain")}))
    for name, r in reference().items():
        results.append(dict(task=SPECIAL, model=name, steps=sum(r["rounds"]), peak=r["rss"]["fit"],
                            fit=r["cpu"]["fit"], predict=r["predict"]["cpu"],
                            **{k: r[k] for k in ("logloss", "brier", "auc")}))
    tasks = pd.DataFrame(results)
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    means = tasks.groupby("model", as_index=False).agg(
        {**dict.fromkeys(("logloss", "auc", "brier", "rank"), "mean"), "fit": "sum", "predict": "sum", "peak": "max"})
    matrix = tasks.pivot(index="task", columns="model", values="logloss")
    contrasts = pd.DataFrame([dict(reference=m, **million.bench.previous.paired(matrix.mixed, matrix[m], .95))
                              for m in METHODS[1:]])
    return dict(tasks=tasks, means=means, contrasts=contrasts, geometry=pd.DataFrame(details))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--task":
        print(source.encode(measure(*sys.argv[2:])).decode().strip())
    else:
        source.run(OUT, signature, jobs, fit, tables)
