"""163. Factorial post-processing of the externally evaluated grid model."""
from copy import deepcopy
import json
from pathlib import Path
import time

from research.external161 import run as old
from boostpaths.stable_duo import StableDuoBoost, _calibrate
import numpy as np
import pandas as pd


source, match = old.source, old.match
OUT = Path("results/163")
ARMS = {"entropy": (.0005, 0.), "projected": (None, .65), "stable": (.0005, .65)}


def prior():
    return {(r["task"], r["seed"], r["model"]): r
            for r in map(json.loads, (old.OUT/"runs.jsonl").read_bytes().splitlines())}


def signature():
    panel = json.loads((old.OUT/"protocol.json").read_bytes())
    for name, digest in panel["files"].items():
        if source.hash_file(name) != digest:
            raise ValueError(f"Changed original file {name}")
    files = ("research/stability163/plan.md", "research/stability163/run.py",
             "src/boostpaths/stable_duo.py", "results/161/protocol.json", "results/161/runs.jsonl")
    return dict(order=panel["order"], seeds=panel["seeds"], params=StableDuoBoost().get_params(),
                modes={k: list(v) for k, v in ARMS.items()}, env=old.bench.previous.environment(),
                files={name: source.hash_file(name) for name in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s) for t in panel["order"] for s in old.SEEDS]


def load(task):
    from research.external161 import first, second
    source_module = first if task in first.TASKS else second
    x, y, test, yt, tr, val, groups = source_module.load(task)
    perm = np.random.default_rng(161031).permutation(len(yt))
    data = tuple(map(np.ascontiguousarray, (x, y, test[perm], yt[perm], np.sort(tr), np.sort(val), groups)))
    if old.metadata(task, data) != json.loads((old.OUT/"protocol.json").read_bytes())["data"][task]:
        raise ValueError("Changed inputs")
    return data


def fit(job):
    task, seed = job
    x, y, test, yt, tr, val, groups = load(task)
    before = prior()[task, seed, "grid"]
    old.warm("grid")
    start = time.process_time()
    m, info = old.train("grid", seed, x, y, tr, val, old.CAP)
    cpu = {"training": time.process_time()-start}
    if (any(before[k] != v for k, v in info.items())
            or source.digest(m.decision_function(test)) != before["attribution"]["raw_hash"]):
        raise ValueError("Original model did not match")
    results = {}
    loss = [curve[n-1] for curve, n in zip(m.validation_curves_, m.rounds_, strict=True)]
    for name, (slack, threshold) in ARMS.items():
        b = deepcopy(m)
        start = time.process_time()
        _calibrate(b, x, groups, slack, threshold)
        cpu[name] = time.process_time()-start
        raw = b.decision_function(test)
        e = match.collect(task, match.SEEDS[old.SEEDS.index(seed)], "tail", b, x, y, test, groups)
        if old.bincheck(e, before, "grid") or source.digest(raw) != e["raw_hash"]:
            raise ValueError("Changed logits")
        e.update(seed=seed, method=name)
        results[name] = dict(weights=b.weights_.tolist(), excess=b.validation_excess_,
                             retention=b.field_retention_.tolist(), drift=b.mean_drift_,
                             **old.bench.previous.metrics(raw, yt), attribution=e)
    return dict(task=task, seed=seed, cpu=cpu, original=before["attribution"]["raw_hash"],
                path_losses=list(map(float, loss)), updated=results)


def tables(rows):
    past = prior()
    changed, costs = {}, {}
    for job, r in zip(jobs(), rows, strict=True):
        task, seed = job
        base = past[task, seed, "grid"]
        if ((task, seed) != (r["task"], r["seed"]) or base["attribution"]["raw_hash"] != r["original"]
                or len(r["path_losses"]) != 6 or set(r["updated"]) != set(ARMS)):
            raise ValueError("Changed training")
        costs[job] = r["cpu"]
        for name, result in r["updated"].items():
            slack, threshold = ARMS[name]
            w, keep, e = result["weights"], result["retention"], result["attribution"]
            if (old.bincheck(e, base, "grid") or abs(result["drift"]) > 1e-10
                    or len(w) != 6 or abs(sum(w)-1) > 1e-10 or min(w) < 0
                    or not 0 <= result["logloss"] < np.inf
                    or len(keep) != base["groups"] or not 0 <= min(keep) <= max(keep) <= 1
                    or not threshold and min(keep) != 1
                    or slack is None and w != base["weights"]
                    or slack is not None and result["excess"] > slack+1e-12
                    or abs(np.dot(w, r["path_losses"])-min(r["path_losses"])-result["excess"]) > 1e-10):
                raise ValueError(("Invalid projection", job, name))
            changed[task, seed, name] = {**base, **result}
    tasks = []
    for task in dict.fromkeys(k[0] for k in jobs()):
        for name in (*match.LIBS, "grid", *ARMS):
            runs = [((changed if name in ARMS else past)[task, s, name]) for s in old.SEEDS]
            metrics = old.combine(runs)
            row = dict(task=task, model=name, **{k: metrics[k] for k in (*old.SCORES, *match.HARM, "max_error")},
                       paths=np.mean([1./np.sum(np.square(r["weights"])) for r in runs]))
            if name not in match.LIBS:
                row.update(**{k: metrics[k] for k in ("exact_fraction90", "exact_top3", "exact_mask_win", "group_error")},
                           training=np.mean([costs[task, s]["training"] for s in old.SEEDS]),
                           extra=np.mean([costs[task, s].get(name, 0.) for s in old.SEEDS]),
                           retention=np.mean([np.mean(r.get("retention", [1.])) for r in runs]))
            tasks.append(row)
    data = pd.DataFrame(tasks)
    data["rank"] = data.groupby("task").logloss.rank()
    means = data.groupby("model", as_index=False).mean(numeric_only=True)
    effects = []
    for metric, direction in old.HARM.items():
        wide = data.pivot(index="task", columns="model", values=metric)
        for name in ARMS:
            for rival in (*match.LIBS, "grid"):
                diff = direction*(wide[name]-wide[rival])
                q = (.975 if rival == "grid" else
                     1-.025/3 if metric == "logloss" else 1-.05/9)
                radius = old.t.ppf(q, len(diff)-1)*diff.sem()
                delta = diff.mean()
                limit = 0. if metric == "logloss" else .03
                effects.append(dict(metric=metric, model=name, rival=rival, delta=delta,
                                    low=delta-radius if rival == "grid" or metric == "logloss" else np.nan,
                                    high=delta+radius, threshold=limit, passed=bool(delta+radius < limit),
                                    wins=int(sum(diff < -1e-12)), losses=int(sum(diff > 1e-12))))
    return dict(means=means, tasks=data, effects=pd.DataFrame(effects))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
