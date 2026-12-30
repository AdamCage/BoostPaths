"""161. Joint external comparison of direct multivariate gates and three libraries."""
from functools import lru_cache
import json
from pathlib import Path
import time
from unittest.mock import patch

from research.holdout100 import bench
from research.external101 import run as match
from research.joint115 import run as source
from research.duo157.run import structure
from boostpaths.duo_table import DuoTableBoost
import numpy as np
import pandas as pd
from scipy.stats import t


OUT = Path("results/161")
CACHE = Path("outputs/external161/prepared")
SEEDS = (161011, 161014)
OURS = ("grid", "duo", "screened")
ALL = (*OURS, *match.LIBS)
CAP = 96
SCORES = ("logloss", "brier", "auc")
HARM = {"logloss": 1, **match.HARM}


def metadata(task, data):
    x, y, test, yt, tr, val, groups = data
    if (x.ndim != 2 or test.ndim != 2 or x.shape[1] != test.shape[1] or x.shape[1] > 32
            or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (x, test))
            or any(a.ndim != 1 or a.dtype != np.int64 for a in (y, yt, tr, val, groups))
            or len(y) != len(x) or len(yt) != len(test)
            or not np.array_equal(np.sort(np.r_[tr, val]), np.arange(len(y)))
            or not np.array_equal(tr, np.sort(tr))
            or any(not np.array_equal(np.unique(v), [0, 1]) for v in (yt, y[tr], y[val]))):
        raise ValueError(f"{task} has invalid arrays")
    meta = match.profile(x, y, test, match.design(task, x, test, groups))
    if not meta["eligible"]:
        raise ValueError(f"{task} has too few rows or fields")
    return dict(**meta, features=x.shape[1], n_train=len(x), n_test=len(test), n_inner=len(tr),
                n_valid=len(val), data_hash=source.digest(x, y, test, yt), split_hash=source.digest(tr, val),
                groups_hash=source.digest(groups), positives=int(y.sum()), test_positives=int(yt.sum()))


def prepare(module, task):
    x, y, test, yt, tr, val, groups = module.load(task)
    perm = np.random.default_rng(161031).permutation(len(yt))
    data = tuple(map(np.ascontiguousarray, (x, y, test[perm], yt[perm], np.sort(tr), np.sort(val), groups)))
    meta = metadata(task, data)
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(CACHE/f"{task}.npz", *data)
    return meta


def signature():
    from . import first, second
    tasks = list(first.TASKS)+list(second.TASKS)
    if len(set(tasks)) != len(tasks) or len(tasks) < 2:
        raise ValueError("Invalid panel")
    meta = {k: prepare(module, k) for module in (first, second) for k in module.TASKS}
    files = ("research/external161/plan.md", "research/external161/run.py", "research/scale_candidates.md",
             "research/external161/first.py", "research/external161/second.py",
             "research/external161/first.md", "research/external161/second.md",
             "src/boostpaths/duo_table.py", "src/boostpaths/branch_table.py",
             "src/boostpaths/partition_table.py", "src/boostpaths/contrast_kernel.py",
             "src/boostpaths/compact_six.py", "src/boostpaths/direction_kernel.py", "src/boostpaths/pathcontrast.py",
             "research/hybrid071/run.py", "research/hybrid071/baselines.py", "research/holdout100/bench.py",
             "research/search083/run.py", "research/sparse072/controls.py", "research/duo157/run.py",
             "research/validation078/bench.py", "research/compact087/run.py", "research/explain079/attribution.py",
             "research/external101/run.py", "research/joint115/run.py", "results/157/protocol.json",
             "env/regularization/uv.lock")
    return dict(order=sorted(tasks, key=lambda k: -meta[k]["n_train"]*meta[k]["features"]),
                data=meta, methods=list(ALL), limit=CAP, seeds=list(SEEDS), env=bench.previous.environment(),
                settings={k: DuoTableBoost(mode=k, n_estimators=CAP).get_params() for k in OURS},
                files={f: source.hash_file(f) for f in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(task, seed, m) for i, task in enumerate(panel["order"])
            for seed in SEEDS for m in (ALL if i % 2 == 0 else ALL[::-1])]


def train(name, seed, x, y, tr, val, cap):
    if name not in OURS:
        with patch.object(bench.baselines, "MAX_ROUNDS", cap):
            return bench.fit(name, x, y, tr, val, seed)
    m = DuoTableBoost(mode=name, n_estimators=cap, random_state=seed)
    m.fit(x, y, validation_indices=val)
    return m, dict(rounds=m.rounds_.tolist(), weights=m.weights_.tolist(),
                   curves_hash=source.digest(*m.validation_curves_), evaluated=list(map(len, m.validation_curves_)))


@lru_cache(maxsize=None)
def warm(name):
    x = np.random.default_rng(161).standard_normal((300, 6))
    m, _ = train(name, SEEDS[0], x, np.arange(300) % 2, np.arange(60, 300), np.arange(60), 3)
    m.decision_function(x[:8])
    if name in OURS:
        m.explain(x[:8])


def measure(task, seed, name, data, cap):
    x, y, test, yt, tr, val, groups = data
    meta = metadata(task, data)
    warm(name)
    start = time.process_time()
    m, info = train(name, seed, x, y, tr, val, cap)
    cpu = time.process_time()-start
    start = time.process_time()
    raw = m.decision_function(test)
    predict = time.process_time()-start
    label = "tail" if name in OURS else name
    start = time.process_time()
    e = match.collect(task, match.SEEDS[SEEDS.index(seed)], label, m, x, y, test, groups)
    elapsed = time.process_time()-start
    if bincheck(e, meta, name) or e["raw_hash"] != source.digest(raw) or metadata(task, data) != meta:
        raise ValueError(f"{task} changed inputs or explanations")
    e.update(seed=seed, method=name)
    return dict(task=task, seed=seed, model=name, **meta, **bench.previous.metrics(raw, yt),
                **info, explain=dict(seconds=elapsed), attribution=e, cpu=cpu, predict=predict,
                geometry=structure(m) if name in OURS else None)


def bincheck(e, meta, name):
    """Flag inconsistencies in either shared or model-native attribution checks."""
    return (any(e[k] != meta[k] for k in ("design_hash", "eligible", "groups", "n"))
            or not 0 <= e["error"] <= 1e-8 or name in OURS and (
                not 0 <= e["group_error"] <= 1e-8 or any(
                    not 0 <= v.get("error", 0.) <= 1e-8 for v in e["oracle"].values())))


def fit(job):
    task, seed, name = job
    with np.load(CACHE/f"{task}.npz", allow_pickle=False) as archive:
        data = tuple(archive[f"arr_{i}"] for i in range(7))
    meta = json.loads((OUT/"protocol.json").read_bytes())["data"][task]
    if metadata(task, data) != meta:
        raise ValueError("Cache does not match protocol")
    return measure(task, seed, name, data, CAP)


def check_record(r, key, meta, cap):
    task, seed, name = key
    e = r["attribution"]
    if ((r["task"], r["seed"], r["model"]) != key or (e["seed"], e["method"]) != (seed, name)
            or any(r[k] != v for k, v in meta.items()) or bincheck(e, meta, name)
            or len(r["weights"]) != 6 or min(r["weights"]) < 0 or abs(sum(r["weights"])-1) > 1e-10
            or len(r["rounds"]) != 6 or len(r["evaluated"]) != 6
            or any(not 1 <= i <= j <= cap for i, j in zip(r["rounds"], r["evaluated"], strict=True))
            or not 0 <= r["logloss"] < np.inf or not 0 <= r["auc"] <= 1 or not 0 <= r["brier"] <= 1):
        raise ValueError(f"{key} invalid record")
    geom = r["geometry"]
    if name in OURS:
        if (len(geom["structure"]) != 6 or not 0 <= geom["weighted"] <= 1+1e-12
                or any(not 0 <= g["continued"] <= g["joint"] <= n or g["levels"] > 4*n
                       or (i not in (1, 5) or name == "duo") and g["joint"]
                       or name != "screened" and g["rejected"]
                       for i, (n, g) in enumerate(zip(r["rounds"], geom["structure"], strict=True)))):
            raise ValueError(f"{key} impossible split structure")
    elif geom is not None:
        raise ValueError("Unexpected library structure")


def combine(pair):
    task, model = pair[0]["task"], pair[0]["model"]
    if ([(r["task"], r["model"], r["seed"]) for r in pair] != [(task, model, s) for s in SEEDS]
            or len({r["design_hash"] for r in pair}) != 1):
        raise ValueError("Wrong pairing")
    a = match.pair(*(dict(r, explain=r["attribution"], model="tail" if model in OURS else model)
                     for r in pair))
    a["model"] = model
    a["n_train"] = pair[0]["n_train"]
    for k in (*SCORES, "cpu", "predict"):
        a[k] = np.mean([r[k] for r in pair])
    a["explain_cpu"] = np.mean([r["explain"]["seconds"] for r in pair])
    if model in OURS:
        for k in ("local", "weighted"):
            a[k] = np.mean([r["geometry"][k] for r in pair])
        for k in ("levels", "joint", "continued", "rejected"):
            a[k] = sum(v[k] for r in pair for v in r["geometry"]["structure"])
    return a


def contrasts(tasks):
    records = []
    for metric, direction in HARM.items():
        wide = tasks.pivot(index="task", columns="model", values=metric)
        for rival in (*match.LIBS, "duo", "screened"):
            diff = (wide.grid-wide[rival])*direction
            n = len(diff)
            predictive = metric == "logloss"
            threshold = 0. if predictive else .03
            primary = rival in match.LIBS
            prob = (1-.025/3 if predictive else 1-.05/9) if primary else .975
            radius = t.ppf(prob, n-1)*diff.sem()
            delta = diff.mean()
            loo = (diff.sum()-diff)/(n-1)
            records.append(dict(metric=metric, rival=rival, primary=primary, delta=delta,
                                low=delta-radius if predictive or not primary else np.nan,
                                high=delta+radius, threshold=threshold, passed=bool(delta+radius < threshold),
                                wins=int(sum(diff < -1e-12)), losses=int(sum(diff > 1e-12)),
                                loo_low=loo.min(), loo_high=loo.max(), worst=diff.idxmax(), best=diff.idxmin()))
    return pd.DataFrame(records)


def tables(rows):
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    indexed = {}
    for key, r in zip(jobs(), rows, strict=True):
        check_record(r, key, cfg["data"][key[0]], CAP)
        indexed[key] = r
    tasks = pd.DataFrame([combine([indexed[k, s, m] for s in SEEDS]) for k in cfg["order"] for m in ALL])
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    means = tasks.groupby("model", as_index=False).agg(
        {**dict.fromkeys((*SCORES, "rank", *match.HARM, "cpu", "predict", "explain_cpu",
                          "exact_fraction90", "exact_top3", "exact_mask_win", "local", "weighted"), "mean"),
         "max_error": "max", "group_error": "max"})
    effects = contrasts(tasks)
    main = effects[effects.primary]
    predictive = int(main[main.metric == "logloss"].passed.sum())
    explanation = int(main[main.metric != "logloss"].passed.sum())
    if not np.isfinite(main.high).all() or len(main) != 12:
        raise ValueError("Missing comparisons")
    decision = pd.DataFrame([dict(tasks=len(cfg["order"]), rows=sum(
        m["n_train"]+m["n_test"] for m in cfg["data"].values()), fits=len(rows),
        predictive=predictive, explanation=explanation, joint=predictive == 3 and explanation == 9)])
    reports = dict(tasks=tasks, means=means, effects=effects, decision=decision)
    if {"nfdb", "fpafod"}.issubset(cfg["order"]) and len(cfg["order"]) >= 4:
        fire = []
        for removed in (("fpafod",), ("nfdb",), ("fpafod", "nfdb")):
            reduced = tasks[~tasks.task.isin(removed)]
            fire.append(contrasts(reduced).assign(excluded="+".join(removed)))
        reports["sensitivity"] = pd.concat(fire, ignore_index=True)
    return reports


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
