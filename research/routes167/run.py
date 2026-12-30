"""167. Factorial ablation of per-parent test choice and candidate dictionary."""
from functools import lru_cache
import json
from pathlib import Path
import time

from research.matched164 import run as controls
from research.fork165.run import FILES
from boostpaths.fork_table import ForkTableBoost, NAMES
import numpy as np
import pandas as pd


source, old, match, prev = controls.source, controls.old, controls.match, controls.prev
OUT = Path("results/167")
ARMS = {("" if switch else "shared_")+geo: dict(geometry=geo, switch=switch)
        for geo in ("axis", "grid", "surface") for switch in (False, True)}


def signature():
    cfg = controls.signature()
    if cfg != json.loads((controls.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed original controls")
    files = (*FILES, "research/routes167/plan.md", "research/routes167/run.py",
             "research/matched164/run.py", "results/164/protocol.json", "results/164/runs.jsonl")
    return dict(order=cfg["order"], seeds=list(old.SEEDS), methods=ARMS,
                params=ForkTableBoost().get_params(), env=old.bench.previous.environment(),
                files={p: source.hash_file(p) for p in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s, name) for t in panel["order"] for s in old.SEEDS for name in ARMS]


def structure(model):
    records = []
    for _, _, _, trees in model.estimators_:
        stats = dict.fromkeys((*NAMES[1:], "levels", "mixed", "continued", "joint", "uses_two"), 0)
        stats.update(trees=len(trees), fields=0)
        for table in trees:
            stats["fields"] += len(table.fields)
            levels = [{} for _ in table.fanout]
            for r in table.describe():
                levels[r["level"]][r["parent"]] = (r["family"], r["columns"])
                stats[r["family"]] += 1
            mixed = sum(len(set(level.values())) > 1 for level in levels)
            if any(len(set(level.values())) > 1+int(model.switch) for level in levels):
                raise ValueError("Menu overflow")
            stats["levels"] += len(levels)
            stats["mixed"] += mixed
            stats["uses_two"] += int(mixed > 0)
            below, continued, joint = set(), False, False
            for level, count in zip(levels, table.fanout, strict=True):
                continued |= bool(below.intersection(level))
                now = {i for i, (name, _) in level.items() if name != "axis"}
                joint |= bool(now)
                below = {i*int(count)+j for i in below.union(now) for j in range(count)}
            stats["continued"] += int(continued)
            stats["joint"] += int(joint)
        records.append(stats)
    return dict(paths=records, **{k: float(sum(w*r[k]/r["trees"]
                for w, r in zip(model.weights_, records, strict=True))) for k in records[0]})


@lru_cache(maxsize=None)
def warm():
    x = np.random.default_rng(167).standard_normal((300, 6))
    model = ForkTableBoost(n_estimators=2).fit(x, np.arange(300) % 2)
    model.explain(x[:8])
    model.decision_function(x[:8])


def info(model):
    return dict(rounds=model.rounds_.tolist(), weights=model.weights_.tolist(),
                curves_hash=source.digest(*model.validation_curves_), evaluated=list(map(len, model.validation_curves_)))


def record(data, meta, seeds, job, model, details, cpu, geometry=None):
    task, seed, name = job
    x, y, test, yt, tr, val, groups = data
    start = time.process_time()
    raw = model.decision_function(test)
    predict = time.process_time()-start
    label = name if name in match.LIBS else "tail"
    start = time.process_time()
    e = match.collect(task, match.SEEDS[seeds.index(seed)], label, model, x, y, test, groups)
    elapsed = time.process_time()-start
    if old.bincheck(e, meta, name if name in match.LIBS else "grid") or e["raw_hash"] != source.digest(raw):
        raise ValueError("Invalid explanation")
    e.update(seed=seed, method=name)
    return dict(task=task, seed=seed, model=name, **meta, **old.bench.previous.metrics(raw, yt),
                **details, explain=dict(seconds=elapsed), attribution=e, cpu=cpu, predict=predict,
                geometry=geometry)


def fit(job):
    task, seed, name = job
    if (old.CACHE/f"{task}.npz").exists():
        with np.load(old.CACHE/f"{task}.npz", allow_pickle=False) as archive:
            data = tuple(archive[f"arr_{i}"] for i in range(7))
    else:
        data = prev.load(task)
    meta = json.loads((old.OUT/"protocol.json").read_bytes())["data"][task]
    if old.metadata(task, data) != meta:
        raise ValueError("Changed data")
    x, y, test, yt, tr, val, groups = data
    warm()
    start = time.process_time()
    m = ForkTableBoost(random_state=seed, **ARMS[name]).fit(x, y, validation_indices=val)
    cpu = time.process_time()-start
    return record(data, meta, old.SEEDS, job, m, info(m), cpu, structure(m))


def control_rows():
    past = prev.prior()
    new = {}
    for r in map(json.loads, (prev.OUT/"runs.jsonl").read_bytes().splitlines()):
        t, s = r["task"], r["seed"]
        for m in controls.OURS:
            new[t, s, m] = {**past[t, s, "grid"], **r["updated"][m], "model": m,
                            "cpu": r["cpu"]["training"]+r["cpu"][m]}
    for r in map(json.loads, (controls.OUT/"runs.jsonl").read_bytes().splitlines()):
        k = r["task"], r["seed"], r["model"]
        new[k] = {**past[k], **r}
    return new


def combine(pair):
    model = pair[0]["model"]
    a = match.pair(*(dict(r, explain=r["attribution"], model=model if model in match.LIBS else "tail")
                     for r in pair))
    a["model"] = model
    a["n_train"] = pair[0]["n_train"]
    for k in (*old.SCORES, "cpu"):
        a[k] = np.mean([r[k] for r in pair])
    a["paths"] = np.mean([1./np.sum(np.square(r["weights"])) for r in pair])
    return a


def effects(view, tag, comparisons):
    points = []
    for metric, direction in old.HARM.items():
        wide = view.pivot(index="task", columns="model", values=metric)
        for name, rival in comparisons:
            d = (wide[name]-wide[rival])*direction
            if not np.isfinite(d).all():
                raise ValueError("Incomplete panel")
            pred = metric == "logloss"
            q = 1-.025/3 if pred else 1-.05/9
            radius = old.t.ppf(q, len(d)-1)*d.sem()
            limit = 0. if pred else .03
            points.append(dict(panel=tag, metric=metric, model=name, rival=rival, delta=d.mean(),
                               low=d.mean()-radius if pred else np.nan, high=d.mean()+radius,
                               passed=bool(d.mean()+radius < limit), wins=int(sum(d < -1e-12)),
                               losses=int(sum(d > 1e-12))))
    return points


def tables(rows):
    by_key = control_rows()
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    routes = []
    for key, r in zip(jobs(), rows, strict=True):
        task, seed, model = key
        meta = json.loads((old.OUT/"protocol.json").read_bytes())["data"][task]
        e = r["attribution"]
        geom = r["geometry"]
        if ((r["task"], r["seed"], r["model"]) != key or (e["seed"], e["method"]) != (seed, model)
                or any(r[k] != v for k, v in meta.items()) or old.bincheck(e, meta, "grid")
                or len(r["weights"]) != 6 or min(r["weights"]) < 0 or abs(sum(r["weights"])-1) > 1e-10
                or len(r["rounds"]) != 6 or len(r["evaluated"]) != 6
                or any(not 1 <= i <= j <= old.CAP for i, j in zip(r["rounds"], r["evaluated"], strict=True))
                or any(not 0 <= p["continued"] <= p["joint"] <= n or p["trees"] != n
                       or p["fields"] > 5*n or not 0 <= p["uses_two"] <= n
                       or not ARMS[model]["switch"] and p["mixed"]
                       or ARMS[model]["geometry"] == "axis" and p["joint"]
                       for n, p in zip(r["rounds"], geom["paths"], strict=True))):
            raise ValueError("Wrong grouping")
        by_key[key] = r
        routes.append(dict(task=task, seed=seed, model=model,
                           **{k: v for k, v in r["geometry"].items() if k != "paths"}))
    data = pd.DataFrame([combine([by_key[t, s, m] for s in old.SEEDS])
                         for t in cfg["order"] for m in (*ARMS, *controls.METHODS)])
    reports, contrasts = dict(routes=pd.DataFrame(routes)), []
    comparisons = [("surface", m) for m in (*ARMS, *controls.METHODS) if m != "surface"]
    comparisons += [(a, b) for a, b in (("grid", "shared_grid"), ("axis", "shared_axis"),
                                         ("shared_surface", "shared_axis"), ("shared_surface", "shared_grid"))]
    for tag in ("all", "without_fires"):
        view = (data if tag == "all" else data[~data.task.isin(("nfdb", "fpafod"))]).copy()
        view["rank"] = view.groupby("task").logloss.rank()
        reports["means" if tag == "all" else tag] = view.groupby("model", as_index=False).mean(numeric_only=True)
        if tag == "all":
            reports["tasks"] = view
        contrasts.extend(effects(view, tag, comparisons))
    return dict(**reports, effects=pd.DataFrame(contrasts))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
