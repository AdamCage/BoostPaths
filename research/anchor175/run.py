"""175. Separate seed sensitivity from the effect of replacing some training profiles."""
import json
from pathlib import Path
import time

from research.ladder173 import run as ladder
from boostpaths.anchored_fork import AnchoredForkBoost
from boostpaths.ladder_fork import LadderForkBoost
import numpy as np
import pandas as pd


source, suite, base, old = ladder.source, ladder.suite, ladder.base, ladder.old
OUT = Path("results/175")
MODELS = ("anchor", "ladder", *suite.match.LIBS)
CAP = ladder.prior.CAP


def signature():
    cfg = ladder.signature()
    if cfg != json.loads((ladder.OUT/"protocol.json").read_bytes()):
        raise ValueError("Changed inputs")
    files = ("research/anchor175/run.py", "research/anchor175/plan.md", "src/boostpaths/anchored_fork.py",
             "results/173/protocol.json", "results/173/runs.jsonl")
    return dict(order=cfg["order"], seeds=cfg["seeds"], cap=CAP, methods=list(MODELS),
                env=old.bench.previous.environment(), files={p: source.hash_file(p) for p in files})


def jobs():
    panel = json.loads((OUT/"protocol.json").read_bytes())
    return [(t, s, m, tag) for t in panel["order"] for s in suite.SEEDS
            for tag in ("drop", "full") for m in (MODELS if tag == "drop" else ("anchor",))]


def perturb(data, task, seed):
    x, y, test, yt, tr, val, groups = data
    d = suite.match.design(task, x, test, groups)
    fixed = np.r_[d.background, d.reserve]
    uid = np.unique(x, axis=0, return_inverse=True)[1].reshape(-1)
    available = np.setdiff1d(uid[tr], uid[fixed])
    rng = np.random.default_rng([175, seed])
    drop = rng.choice(available, int(np.floor(.1*len(available))), replace=False)
    keep = ~np.isin(uid, drop)
    if not keep[fixed].all() or not keep[val].all():
        raise ValueError("Changed protected rows")
    inner = np.flatnonzero(np.isin(np.flatnonzero(keep), tr))
    valid = np.flatnonzero(np.isin(np.flatnonzero(keep), val))
    return (x[keep], y[keep], test, yt, inner, valid, groups), np.flatnonzero(keep)


def fit(job):
    task, seed, name, tag = job
    data, meta = suite.load(task)
    if tag == "full":
        reduced, ids = data, np.arange(len(data[0]))
    else:
        reduced, ids = perturb(data, task, seed)
    x, y, _, _, tr, val, g = reduced
    if name in suite.match.LIBS:
        old.warm(name)
    else:
        base.warm()
    start = time.process_time()
    if name in suite.match.LIBS:
        model, stats = suite.train(name, seed, reduced, CAP)
    else:
        cls = AnchoredForkBoost if name == "anchor" else LadderForkBoost
        model = cls(n_estimators=CAP, random_state=seed).fit(x, y, validation_indices=val)
        stats = dict(**base.info(model), path_losses=model.validation_loss_.tolist())
    cpu = time.process_time()-start
    stats.update(panel=tag, retained=len(x), training_hash=source.digest(ids, tr, val))
    # Original data are used only to look up identical background and masking rows.
    return base.record(data, meta, suite.SEEDS, job[:3], model, stats, cpu)


def tables(rows):
    cfg = json.loads((suite.OUT/"protocol.json").read_bytes())
    records = {}
    for folder in (ladder.OUT, ladder.prior.OUT):
        for r in map(json.loads, (folder/"runs.jsonl").read_bytes().splitlines()):
            if r["model"] in MODELS:
                records[r["task"], r["seed"], r["model"], "full"] = r
    for key, r in zip(jobs(), rows, strict=True):
        t, seed, name, tag = key
        meta = cfg["data"][t]
        old.check_record(r, key[:3], meta, CAP)
        if (tag != r["panel"] or name not in suite.match.LIBS and old.bincheck(r["attribution"], meta, "grid")
                or not np.array_equal(suite.entropy_weights(r["path_losses"], cfg["slack"]), r["weights"])):
            raise ValueError("Changed data")
        if tag == "full":
            ref = records[t, seed, "ladder", tag]
            if any(r[k][i] != ref[k][i] for i in (1, 3, 5) for k in ("path_losses", "evaluated", "rounds")):
                raise ValueError("Changed joint trajectories")
        records[key] = r
    points, reports, contrasts = [], [], []
    for t in suite.REAL:
        for seed in suite.SEEDS:
            if len({records[t, seed, m, "drop"]["training_hash"] for m in MODELS}) != 1:
                raise ValueError("Unpaired fits")
        for tag in ("full", "drop"):
            for name in MODELS:
                pair = [records[t, s, name, tag] for s in suite.SEEDS]
                value = base.combine(pair)
                value.update(panel=tag, retained=np.mean([v.get("retained", v["n_train"]) for v in pair]))
                if name == "anchor":
                    if any(pair[0][k][i] != pair[1][k][i] for i in (0, 2, 4)
                           for k in ("path_losses", "evaluated", "rounds") if tag == "full"):
                        raise ValueError("Unexpected change in full-data paths")
                    value["joint_mass"] = np.mean([sum(v["weights"][1::2]) for v in pair])
                points.append(value)
    tasks = pd.DataFrame(points)
    tasks["rank"] = tasks.groupby(["panel", "task"]).logloss.rank()
    for tag in ("full", "drop"):
        view = tasks[tasks.panel == tag]
        reports.append(view.groupby("model", as_index=False).mean(numeric_only=True).assign(panel=tag))
        contrasts.extend(base.effects(view, tag, [("anchor", m) for m in MODELS[1:]]))
    return dict(tasks=tasks, means=pd.concat(reports, ignore_index=True), effects=pd.DataFrame(contrasts))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
