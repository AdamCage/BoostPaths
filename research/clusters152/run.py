"""152. Exploratory grouped validation on source-keyed tasks from 143."""
from functools import lru_cache
import gzip
import json
from pathlib import Path
import time

from research.confirm143 import bench, panel
from research.holdout131.panel import _components
from research.joint115 import run as source
from research.validation078.bench import paired
from boostpaths.clustered import ClusterTableBoost, cluster_split
from boostpaths.concentrated import ConcentratedTableBoost
import numpy as np
import pandas as pd


OUT = Path("results/152")
SEED = bench.OUTERS[0]
ARMS = ("cluster", "whole", "cat_whole")
PAIRS = (("cluster", "whole"), ("whole", "concentrated"), ("cat_whole", "catboost"),
         ("cluster", "cat_whole"), ("whole", "cat_whole"), ("cluster", "concentrated"))


def tasks():
    return [t for t, (part, mod) in panel._registry().items() if mod._SOURCES[t].key]


def jobs():
    names = sorted(tasks(), key=lambda t: -panel.metadata(t)["rows"])
    return [(t, a) for t in names for a in ARMS]


def inputs(t):
    mod = panel._registry()[t][1]
    frame, y, keys = mod._prepare(t)
    design = mod.load_design(t, SEED)
    ids = frame.index.get_indexer(design.tr_rows)
    if (ids < 0).any() or not np.array_equal(y[ids], design.y):
        raise ValueError("Changed source order")
    units = _components(frame.iloc[ids], np.asarray(keys)[ids])
    x, y, test, yt, g = design.x, design.y, design.test, design.yt, design.groups
    splits = {s: cluster_split(y, units, s) for s in bench.seeds(SEED)}
    ordinary = {s: bench.previous.split(x, y, s) for s in splits}
    if any(len(np.intersect1d(units[a], units[b])) for a, b in splits.values()):
        raise ValueError("Cluster overlap")
    shared = [int(np.isin(units[b], units[a]).sum()) for a, b in ordinary.values()]
    data = dict(data_hash=bench.digest(x, y, test, yt), rows_hash=bench.digest(design.tr_rows, design.test_rows),
                groups_hash=bench.digest(g), units_hash=bench.digest(units), n_units=len(np.unique(units)),
                ordinary_overlap=sum(shared)/sum(len(b) for _, b in ordinary.values()),
                validation=[len(b) for _, b in splits.values()],
                blocks=[len(np.unique(units[b])) for _, b in splits.values()],
                split_hash=[bench.digest(a, b) for a, b in splits.values()])
    return data, (x, y, test, yt, g, units, splits)


def signature():
    return dict(tasks=tasks(), seed=SEED, arms=list(ARMS), archive=bench.locked(False)[1],
                files={p: source.hash_file(p) for p in ("results/143/checksums.json", "results/143/runs.jsonl.gz",
                       "research/clusters152/run.py", "research/clusters152/plan.md", "research/joint115/run.py",
                       "src/boostpaths/clustered.py", "src/boostpaths/streamed.py")},
                parameters=ClusterTableBoost(random_state=SEED).get_params(),
                design={t: inputs(t)[0] for t in tasks()})


@lru_cache(maxsize=1)
def control():
    with gzip.open(bench.ROOT/"runs.jsonl.gz", "rt") as file:
        return {(r["task"], r["model"]): r for r in map(json.loads, file)
                if r["outer"] == r["seed"] == SEED and r["model"] in ("concentrated", "catboost")}


def fit(job):
    t, arm = job
    meta, (x, y, test, yt, g, units, splits) = inputs(t)
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    if meta != cfg["design"][t]:
        raise ValueError("Input changes")
    start = time.process_time()
    if arm == "cluster":
        model = ClusterTableBoost(random_state=SEED).fit(x, y, units=units, groups=g)
        if model.validation_sizes_[:, 1].tolist() != meta["validation"]:
            raise ValueError("Wrong validation sizes")
    elif arm == "whole":
        vals = [v for a, v in splits.values()]
        model = ConcentratedTableBoost(random_state=SEED).fit(x, y, groups=g, validation_splits=vals)
    else:
        model, _ = bench.fit("catboost", x, y, g, splits, SEED)
    cpu = time.process_time()-start
    raw = model.decision_function(test)
    result = dict(task=t, model=arm, cpu=cpu, raw_hash=bench.digest(raw), **meta, **bench.previous.metrics(raw, yt))
    if arm != "cat_whole":
        ref, phi = model.explain(test[:8], reference=x[0], groups=g)
        result.update(rounds=model.rounds_.tolist(), weights=model.weights_.tolist(),
                      error=float(abs(raw[:8]-ref-phi.sum(1)).max()), phi_hash=bench.digest(phi),
                      curves_hash=bench.digest(*(c for m in model.components_ for c in m.validation_curves_)))
    return result


def tables(rows):
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    scores, hashes = [], {}
    for key, r in zip(jobs(), rows, strict=True):
        t, m = key
        meta = cfg["design"][t]
        ref = control()[t, "concentrated"]
        if ((r["task"], r["model"]) != key or any(r[k] != v for k, v in meta.items())
                or any(r[k] != ref[k] for k in ("data_hash", "rows_hash", "groups_hash"))
                or not 0 <= r["logloss"] < np.inf):
            raise ValueError("Input mismatch")
        if m != "cat_whole" and (not 0 <= r["error"] <= 1e-8
                or hashes.setdefault(t, r["curves_hash"]) != r["curves_hash"]):
            raise ValueError("Changed pilot curves or attributions")
        batch = [r]
        if m == "cluster":
            batch.extend(control()[t, name] for name in ("concentrated", "catboost"))
        for q in batch:
            scores.append(dict(task=t, model=q["model"], units=meta["n_units"], overlap=meta["ordinary_overlap"],
                               **{k: q[k] for k in ("logloss", "brier", "auc", "cpu")}))
    frame = pd.DataFrame(scores)
    p = frame.pivot(index="task", columns="model", values="logloss")
    effects = [dict(model=a, reference=b, **paired(p[a], p[b], .95)) for a, b in PAIRS]
    stats = frame.groupby("model", as_index=False)[["logloss", "auc", "brier", "cpu"]].mean()
    return dict(tasks=frame, effects=pd.DataFrame(effects), means=stats)


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
