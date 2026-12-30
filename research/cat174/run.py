"""174. Match CatBoost's Newton-step parameter during selection and refitting."""
import json
from pathlib import Path
import time
from unittest.mock import patch

from research.horizon172 import run as horizon
from research.hybrid071 import run as hashing
from boostpaths.pathcontrast import path_weights
from boostpaths.stable_duo import entropy_weights
import numpy as np
import pandas as pd

suite, source = horizon.suite, horizon.source
OUT = Path("results/174")
ARMS = {"cat1": 1, "cat10": 10}
OLD = ("cat169", "cat172")
OURS = ("calibrated", "surface")
MODELS = (*ARMS, *OLD, *OURS)
RIVALS = [(m, r) for m in OURS for r in (*ARMS, *OLD)]
RIVALS += [(m, r) for m in ARMS for r in OLD] + [("cat1", "cat10")]
CAP = 768


def _registry(number):
    return json.loads(Path(f"results/{number}/protocol.json").read_bytes())


def signature():
    parent = _registry(172)
    if parent != horizon.signature() or parent["cap"] != CAP or parent["env"]["packages"]["catboost"] != "1.2.10":
        raise ValueError("Changed original horizon experiment")
    files = ("research/cat174/plan.md", "research/cat174/run.py", "research/horizon172/run.py",
             "research/suite169/run.py", "research/joint115/run.py", "research/routes167/run.py",
             "research/holdout100/bench.py", "research/external101/run.py", "research/explain079/attribution.py",
             "research/hybrid071/baselines.py", "research/search083/run.py", "research/sparse072/controls.py",
             "src/boostpaths/pathcontrast.py", "src/boostpaths/stable_duo.py",
             "results/169/protocol.json", "results/169/runs.jsonl", "results/172/protocol.json",
             "results/172/runs.jsonl")
    return dict(order=parent["order"], seeds=parent["seeds"], cap=CAP, arms=ARMS,
                methods=list(MODELS), rivals=list(map(list, RIVALS)), env=parent["env"],
                slack=_registry(169)["slack"], files={p: source.hash_file(p) for p in files})


def jobs():
    return [(t, s, m) for i, t in enumerate(_registry(172)["order"]) for s in suite.SEEDS
            for m in (tuple(ARMS) if i % 2 == 0 else tuple(reversed(ARMS)))]


def fit(job):
    task, seed, name = job
    data, meta = suite.load(task)
    suite.old.warm("catboost")
    backend = suite.old.bench.baselines
    train = backend._train
    curves, params = [], []

    def fixed(library, settings, x, y, rounds, valid=None):
        if library != "catboost" or "leaf_estimation_iterations" in settings:
            raise ValueError("Unexpected base settings")
        model, curve = train(library, dict(settings, leaf_estimation_iterations=ARMS[name]),
                             x, y, rounds, valid)
        actual = model.get_all_params()
        if (actual["leaf_estimation_iterations"] != ARMS[name]
                or actual["leaf_estimation_method"] != "Newton"):
            raise ValueError("Unexpected effective leaf parameters")
        params.append(dict(steps=actual["leaf_estimation_iterations"], method=actual["leaf_estimation_method"],
                           stage="search" if valid is not None else "refit", requested=int(rounds)))
        if valid is not None:
            curves.append(np.asarray(curve, dtype=np.float64))
        return model, curve

    start = time.process_time()
    with patch.object(backend, "_train", fixed):
        model, stats = suite.train("catboost", seed, data, CAP)
    cpu = time.process_time() - start
    row = suite.base.record(data, meta, suite.SEEDS, (task, seed, "catboost"), model, stats, cpu)
    row["model"] = row["attribution"]["method"] = name
    row.update(params=params, curves=[c.tolist() for c in curves],
               prefix_hash=hashing.digest(*(c[:96] for c in curves)))
    return row


def _old(number):
    data = {}
    path = Path(f"results/{number}/runs.jsonl")
    for r in map(json.loads, path.read_bytes().splitlines()):
        if r["task"] not in suite.REAL:
            continue
        model = r["model"]
        if model == "catboost":
            model = f"cat{number}"
        elif number == 169 or model not in OURS:
            continue
        data[r["task"], r["seed"], model] = r
    return data


def _check_fit(key, row, meta):
    task, seed, name = key
    suite.old.check_record(row, key, meta, CAP)
    curves = [np.asarray(c, dtype=np.float64) for c in row["curves"]]
    rounds, _ = path_weights(curves, meta["n_valid"])
    losses = [float(c[n-1]) for c, n in zip(curves, rounds, strict=True)]
    params = [dict(steps=ARMS[name], method="Newton", stage=stage, requested=int(n))
              for stage, ns in (("search", [CAP]*6), ("refit", rounds)) for n in ns]
    if (row["params"] != params or hashing.digest(*curves) != row["curves_hash"]
            or hashing.digest(*(c[:96] for c in curves)) != row["prefix_hash"]
            or not np.array_equal(rounds, row["rounds"]) or row["path_losses"] != losses
            or row["evaluated"] != list(map(len, curves))
            or not np.array_equal(entropy_weights(losses, .0005), row["weights"])):
        raise ValueError(f"{key} changed curve, weight or parameter")


def _link(task, seed, by_key):
    a, b, low, high = (by_key[task, seed, m] for m in (*ARMS, *OLD))
    narrow = high["features"] < 20
    same = not narrow or min(high["rounds"]) >= 200
    return dict(task=task, seed=seed, narrow=narrow,
                prefix169=(a if narrow else b)["prefix_hash"] == low["curves_hash"],
                curves172=b["curves_hash"] == high["curves_hash"],
                selection172=all(b[k] == high[k] for k in ("path_losses", "weights", "rounds", "evaluated")),
                refits_switched=sum(narrow and n < 200 for n in high["rounds"]),
                expect_match=same, raw_match=b["attribution"]["raw_hash"] == high["attribution"]["raw_hash"],
                predictions_match=b["pred_hash"] == high["pred_hash"],
                attribution_match=dict(b["attribution"], method="catboost") == high["attribution"])


def tables(rows):
    meta = _registry(169)["data"]
    records = _old(169) | _old(172)
    for key, row in zip(jobs(), rows, strict=True):
        _check_fit(key, row, meta[key[0]])
        records[key] = row
    links = [_link(t, s, records) for t in suite.REAL for s in suite.SEEDS]
    points = []
    for task in suite.REAL:
        for name in MODELS:
            pair = [records[task, s, name] for s in suite.SEEDS]
            for r in pair:
                if any(r[k] != v for k, v in meta[task].items()):
                    raise ValueError(f"{task} data mismatch")
            point = suite.base.combine([dict(r, model=name if name in OURS else "catboost") for r in pair])
            point.update(model=name, predict=np.mean([r["predict"] for r in pair]),
                         explain=np.mean([r["explain"]["seconds"] for r in pair]),
                         selected=np.mean([n for r in pair for n in r["rounds"]]),
                         evaluated=np.mean([n for r in pair for n in r["evaluated"]]),
                         at_cap=sum(n == (96 if name == "cat169" else CAP)
                                    for r in pair for n in r["evaluated"]))
            points.append(point)
    tasks = pd.DataFrame(points)
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    means, effects, sensitivity = [], [], []
    for tag, view in (("real", tasks), ("narrow", tasks[tasks.features < 20])):
        means.append(view.groupby("model", as_index=False).mean(numeric_only=True).assign(panel=tag))
        effects.extend(suite.base.effects(view, tag, RIVALS))
        wide = view.pivot(index="task", columns="model", values="logloss")
        for a, b in RIVALS:
            d = wide[a] - wide[b]
            loo = (d.sum()-d)/(len(d)-1)
            sensitivity.append(dict(panel=tag, model=a, rival=b, median=d.median(),
                                    min_loo=loo.min(), max_loo=loo.max(),
                                    most_favorable_to_us=loo.idxmax(), most_unfavorable_to_us=loo.idxmin()))
    return dict(tasks=tasks, means=pd.concat(means, ignore_index=True), effects=pd.DataFrame(effects),
                sensitivity=pd.DataFrame(sensitivity), linkage=pd.DataFrame(links))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
