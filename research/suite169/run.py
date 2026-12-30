"""169. Joint predictive and explanation evaluation on new external sources."""
import json
from pathlib import Path
import time

from research.consensus168 import run as selection
from research.suite169 import standard, extra
from boostpaths.calibrated_fork import CalibratedForkBoost
from boostpaths.fork_table import ForkTableBoost
from boostpaths.stable_duo import StableDuoBoost, entropy_weights
import numpy as np
import pandas as pd

base = selection.base
source, old, match, controls = base.source, base.old, base.match, base.controls
OUT = Path("results/169")
CACHE = Path("outputs/suite169/prepared")
SEEDS = (169011, 169014)
REAL = (*standard.REAL, *extra.TASKS)
PANELS = dict(real=REAL, openml=standard.REAL, blocks=extra.TASKS[:5],
              temporal=extra.TASKS[5:], non_temporal=REAL[:-3], simulation=standard.SIM)
ARMS = ("calibrated", "surface", "shared_surface", "axis", "entropy")
MODELS = (*ARMS, *match.LIBS)
CAP = 96


def estimator(name, seed, cap=CAP):
    kw = dict(random_state=seed, n_estimators=cap)
    if name == "calibrated":
        return CalibratedForkBoost(**kw)
    if name == "entropy":
        return StableDuoBoost(threshold=0., **kw)
    return ForkTableBoost(**kw, **base.ARMS[name])


def metadata(task, data):
    x, y, test, yt, tr, val, groups = data
    if (x.ndim != 2 or test.ndim != 2 or x.shape[1] != test.shape[1] or x.shape[1] > 128
            or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (x, test))
            or any(a.ndim != 1 or a.dtype != np.int64 for a in (y, yt, tr, val, groups))
            or len(y) != len(x) or len(yt) != len(test)
            or not np.array_equal(np.sort(np.r_[tr, val]), np.arange(len(y)))
            or not np.array_equal(tr, np.sort(tr)) or not np.array_equal(val, np.sort(val))
            or any(not np.array_equal(np.unique(v), [0, 1]) for v in (yt, y[tr], y[val]))):
        raise ValueError(f"{task} has invalid arrays")
    meta = match.profile(x, y, test, match.design(task, x, test, groups))
    if not meta["eligible"]:
        raise ValueError("Insufficient examples or raw fields")
    return dict(**meta, features=x.shape[1], n_train=len(x), n_test=len(test), n_inner=len(tr),
                n_valid=len(val), data_hash=source.digest(x, y, test, yt), split_hash=source.digest(tr, val),
                groups_hash=source.digest(groups), positives=int(y.sum()), test_positives=int(yt.sum()))


def prepare(task):
    module = standard if task in standard.TASKS else extra
    x, y, test, yt, tr, val, groups = module.load(task)
    perm = np.random.default_rng(169031).permutation(len(yt))
    data = tuple(map(np.ascontiguousarray, (x, y, test[perm], yt[perm], np.sort(tr), np.sort(val), groups)))
    meta = metadata(task, data)
    ids = np.unique(np.vstack((x, test)), axis=0, return_inverse=True)[1].reshape(-1)
    if np.isin(ids[tr], ids[val]).any() or np.isin(ids[:len(x)], ids[len(x):]).any():
        raise ValueError(f"{task} crosses split boundaries")
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(CACHE/f"{task}.npz", *data)
    return meta


def signature():
    if (selection.signature() != json.loads((selection.OUT/"protocol.json").read_bytes())
            or list(pd.read_csv(selection.OUT/"means.csv").query("selected").model) != ["amplitude"]
            or selection.ARMS["amplitude"] != (CalibratedForkBoost().strength, CalibratedForkBoost().threshold)):
        raise ValueError("Development rule changed")
    tasks = (*REAL, *standard.SIM)
    if len(set(tasks)) != 19 or PANELS["temporal"] != ("sncfcancel", "roughsea", "ifaflow"):
        raise ValueError("Invalid panels")
    meta = {t: prepare(t) for t in tasks}
    files = ("research/suite169/plan.md", "research/suite169/run.py",
             *(f"research/suite169/{n}.{ext}" for n in ("standard", "extra") for ext in ("py", "md")),
             "research/suite169/standard_plan.md", "research/suite169/extra_plan.md",
             "src/boostpaths/calibrated_fork.py", "results/168/means.csv", "results/168/protocol.json",
             "results/168/runs.jsonl", "research/consensus168/run.py", "research/routes167/run.py",
             "research/external161/run.py", "research/matched164/run.py", "research/external101/run.py")
    return dict(order=sorted(tasks, key=lambda k: -meta[k]["n_train"]*meta[k]["features"]),
                data=meta, panels={k: list(v) for k, v in PANELS.items()}, methods=list(MODELS),
                primary=ARMS[0], seeds=list(SEEDS), slack=controls.SLACK, cap=CAP,
                params={k: estimator(k, 0).get_params() for k in ARMS}, env=old.bench.previous.environment(),
                files={p: source.hash_file(p) for p in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s, m) for i, t in enumerate(panel["order"]) for s in SEEDS
            for m in (MODELS if i % 2 == 0 else MODELS[::-1])]


def load(task):
    with np.load(CACHE/f"{task}.npz", allow_pickle=False) as archive:
        data = tuple(archive[f"arr_{i}"] for i in range(7))
    meta = json.loads((OUT/"protocol.json").read_bytes())["data"][task]
    if metadata(task, data) != meta:
        raise ValueError("Cache does not match protocol")
    return data, meta


def train(name, seed, data, cap):
    x, y, test, yt, tr, val, groups = data
    diagnostic = {}
    if name in match.LIBS:
        model, info, loss = controls.train(name, seed, x, y, tr, val, cap)
        model.weights = entropy_weights(loss, controls.SLACK)
        info["weights"] = model.weights.tolist()
    else:
        model = estimator(name, seed, cap)
        kw = {"groups": groups} if name in ("entropy", "calibrated") else {}
        model.fit(x, y, validation_indices=val, **kw)
        info = base.info(model)
        loss = [float(v[n-1]) for v, n in zip(model.validation_curves_, model.rounds_, strict=True)]
        if name == "calibrated":
            diagnostic = selection.diagnostics(model)
    return model, dict(**info, path_losses=loss, correction=diagnostic)


def fit(job):
    task, seed, name = job
    data, meta = load(task)
    if name in match.LIBS or name == "entropy":
        old.warm(name if name in match.LIBS else "grid")
    else:
        base.warm()
    start = time.process_time()
    model, stats = train(name, seed, data, CAP)
    cpu = time.process_time()-start
    geom = base.structure(model) if name in ARMS[:-1] else None
    r = base.record(data, meta, SEEDS, job, model, stats, cpu, geom)
    if metadata(task, data) != meta:
        raise ValueError("Input changed")
    return r


def checked(rows):
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    result = {}
    for key, r in zip(jobs(), rows, strict=True):
        task, seed, name = key
        meta = cfg["data"][task]
        old.check_record(dict(r, geometry=None), key, meta, CAP)
        if (name in ARMS and old.bincheck(r["attribution"], meta, "grid")
                or not np.array_equal(entropy_weights(r["path_losses"], controls.SLACK), r["weights"])):
            raise ValueError(("Weights or explanation changed", key))
        result[key] = r
    for task in cfg["order"]:
        for seed in SEEDS:
            a, b = [result[task, seed, m] for m in ARMS[:2]]
            if (any(a[k] != b[k] for k in ("geometry", "weights", "curves_hash", "rounds", "path_losses"))
                    or abs(a["correction"]["drift"]) > 1e-10):
                raise ValueError("Projection must preserve training paths")
    return result


def tables(rows):
    by_key = checked(rows)
    points, estimates, contrasts, sensitivity = [], [], [], []
    for t in (*REAL, *standard.SIM):
        for m in MODELS:
            pair = [by_key[t, s, m] for s in SEEDS]
            values = base.combine(pair)
            for k in ("predict", "explain"):
                values[k] = np.mean([r[k] if k == "predict" else r[k]["seconds"] for r in pair])
            points.append(values)
    tasks = pd.DataFrame(points)
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    for tag, names in PANELS.items():
        view = tasks[tasks.task.isin(names)]
        report = view.groupby("model", as_index=False).mean(numeric_only=True)
        estimates.append(report.assign(panel=tag))
        contrasts.extend(base.effects(view, tag, [(ARMS[0], k) for k in MODELS[1:]]))
        wide = view.pivot(index="task", columns="model", values="logloss")
        for rival in MODELS[1:]:
            d = wide[ARMS[0]]-wide[rival]
            loo = (d.sum()-d)/(len(d)-1)
            sensitivity.append(dict(panel=tag, rival=rival, median=d.median(), min_loo=loo.min(),
                                    max_loo=loo.max(), most_favorable_to_us=loo.idxmax(),
                                    most_unfavorable_to_us=loo.idxmin()))
    return dict(tasks=tasks, means=pd.concat(estimates, ignore_index=True), effects=pd.DataFrame(contrasts),
                sensitivity=pd.DataFrame(sensitivity))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
