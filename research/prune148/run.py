"""148. Compare transfer scoring and within-tree stopping on the known 131 designs."""
from functools import lru_cache
from pathlib import Path
import time

from research.holdout131 import bench
from research.shift147 import run as simulation
import numpy as np
import pandas as pd
from scipy.special import expit

source = simulation.source
OUT = Path("results/148")
ARMS = (*simulation.ARMS, "fixed_stop", "dictionary_stop")
COMPARISONS = (("profile", "fixed"), ("stop", "fixed_stop"), ("profile", "axis"),
               ("profile", "dictionary"), ("stop", "dictionary_stop"), ("stop", "profile"))
SEEDS = bench.SEEDS
DEPTH = 4
COUNTS = ("levels", "multi", "continued", "trees_multi", "trees_continued", "empty", "short",
          "unfilled", "one_nominee", "two_nominees", "nonpositive")
METRICS = ("logloss", "brier", "auc")
TIMES = ("cpu", "predict", "explain")
HASHES = ("curves_hash", "pred_hash", "raw_hash", "phi_hash", "structure_hash")
FIELDS = ("task", "seed", "model", "rounds", "evaluated", "error", *METRICS, *TIMES, *COUNTS)


def estimator(name, seed):
    if name not in ARMS:
        raise ValueError("Unexpected arm")
    base = name.removesuffix("_stop")
    model = simulation.estimator(base, seed, ordered=False)
    return model.set_params(depth=DEPTH, n_estimators=160, patience=30, pilot_size=None,
                            stop=name == "stop" or name.endswith("_stop"))


def signature():
    cfg, stamp = bench.locked(True)
    if tuple(SEEDS) != (131011, 131012, 131013) or len(cfg["tasks"]) != 20:
        raise ValueError("Unexpected development panel")
    files = ("research/prune148/plan.md", "research/prune148/run.py", "research/shift147/run.py",
             "research/shift147/plan.md", "research/joint115/run.py", "src/boostpaths/split_transfer.py",
             "src/boostpaths/adaptive_split.py", "src/boostpaths/adaptive_kernel.py",
             "results/147/protocol.json")
    return dict(prior=stamp, tasks=cfg["tasks"], seeds=list(SEEDS),
                settings={m: estimator(m, 0).get_params() for m in ARMS},
                contrasts=[list(pair) for pair in COMPARISONS],
                files={p: source.hash_file(p) for p in files})


@lru_cache(maxsize=1)
def config():
    return bench.locked(False)[0]


def jobs():
    p = config()
    designs = [p["splits"][t][str(s)] for t in p["tasks"] for s in SEEDS]
    designs.sort(key=lambda d: (-d["n_train"]*d["features"], d["task"], d["seed"]))
    return [(d["task"], d["seed"], name) for d in designs for name in ARMS]


@lru_cache(maxsize=2)
def inputs(task, seed):
    p = config()
    meta, data, _ = bench.prepare(task, seed, task in p["categorical_tasks"])
    if meta != p["splits"][task][str(seed)]:
        raise ValueError("Changed inputs or inner design")
    return meta, data


def structure(trees):
    counts = dict.fromkeys(COUNTS, 0)
    per_level = np.zeros((DEPTH, 5), dtype=np.int64)
    traces = []
    for tree in trees:
        k = tree.kind
        scores = tree.scores
        n = len(k)
        if (n > DEPTH or scores.shape != (n, 4) or np.any((k < 1) | (k > 5))
                or not np.isfinite(scores[:, 2:]).all()
                or np.isnan(scores[:, :2]).any() or np.isposinf(scores[:, :2]).any()
                or not np.array_equal(k > 1, scores[:, 1] > scores[:, 0])
                or not np.array_equal(scores[:, 2], np.maximum(scores[:, 0], scores[:, 1]))):
            raise ValueError("Unexpected accepted split")
        traces.extend((k, scores))
        multi = k > 1
        both = np.isfinite(scores[:, :2]).all(axis=1)
        counts["trees_multi"] += int(multi.any())
        counts["trees_continued"] += int(multi[:-1].any())
        counts["empty"] += int(not n)
        counts["short"] += int(n < DEPTH)
        per_level[:n, 0] += 1
        per_level[:n, 1] += multi
        if n > 1:
            per_level[:n-1, 2] += multi[:-1]
        per_level[:n, 3] += both
        per_level[:n, 4] += scores[:, 2] <= 0.
    for name, value in zip(("levels", "multi", "continued", "two_nominees", "nonpositive"),
                           per_level.sum(axis=0), strict=True):
        counts[name] = int(value)
    counts["one_nominee"] = counts["levels"]-counts["two_nominees"]
    counts["unfilled"] = DEPTH*len(trees)-counts["levels"]
    return dict(counts, per_level=per_level.tolist(), structure_hash=bench.digest(*traces))


def fit(job):
    task, seed, name = job
    meta, (x, y, test, yt, tr, val, groups, _) = inputs(task, seed)
    model = estimator(name, seed)
    start = time.process_time()
    model.fit(x, y, validation_indices=val)
    cpu = time.process_time()-start
    start = time.process_time()
    raw = model.decision_function(test)
    predict = time.process_time()-start
    start = time.process_time()
    base, phi = model.explain(test[:8], reference=x[0], groups=groups)
    explain = time.process_time()-start
    curve = model.validation_loss_
    if (raw.shape != yt.shape or not np.isfinite(raw).all() or phi.shape != (8, meta["groups"])
            or not np.isfinite(curve).all() or len(model.estimators_) != model.rounds_
            or model.rounds_ != int(curve.argmin())+1 or bench.digest(x, y, test, yt) != meta["data_hash"]
            or bench.digest(tr, val) != meta["split_hash"] or bench.digest(groups) != meta["groups_hash"]):
        raise ValueError("Invalid prediction, horizon or modified inputs")
    np.testing.assert_allclose(model.predict_proba(test[:8]), np.column_stack((expit(-raw[:8]), expit(raw[:8]))),
                               atol=1e-12, rtol=0.)
    return dict(**meta, model=name, cpu=cpu, predict=predict, explain=explain,
                raw_hash=bench.digest(raw), phi_hash=bench.digest(phi), curves_hash=bench.digest(curve),
                rounds=int(model.rounds_), evaluated=len(curve), error=float(abs(base+phi.sum(1)-raw[:8]).max()),
                **bench.previous.metrics(raw, yt), **structure(model.estimators_))


def validate(row, meta):
    n, tree, m = row["levels"], row["rounds"], row["model"]
    v = np.asarray(row["per_level"])
    if (any(row[k] != value for k, value in meta.items())
            or not all(bench.previous._hash_ok(row[k]) for k in HASHES)
            or not all(0 <= row[k] < np.inf for k in ("logloss", *TIMES))
            or not (0 <= row["auc"] <= 1 and 0 <= row["brier"] <= 1 and 0 <= row["error"] <= 1e-8)
            or not all(type(row[k]) is int and row[k] >= 0 for k in (*COUNTS, "rounds", "evaluated"))
            or not 1 <= tree <= row["evaluated"] <= 160
            or row["evaluated"] != min(160, tree+30)
            or v.shape != (DEPTH, 5) or v.dtype.kind not in "iu" or np.any(v < 0)):
        raise ValueError("Invalid design, prediction or stopping metadata")
    if (v.sum(axis=0).tolist() != [n, row["multi"], row["continued"], row["two_nominees"], row["nonpositive"]]
            or row["unfilled"]+n != DEPTH*tree or row["one_nominee"]+row["two_nominees"] != n
            or np.any(v[:, 1:] > v[:, :1]) or np.any(np.diff(v[:, 0]) > 0)
            or np.any(v[:, 2] > v[:, 1]) or np.any(v[:-1, 2] > v[1:, 0]) or v[-1, 2]
            or row["empty"]+v[0, 0] != tree or row["short"]+v[-1, 0] != tree
            or not row["trees_continued"] <= row["trees_multi"] <= min(tree, row["multi"])
            or row["trees_continued"] > row["continued"] or row["multi"]-row["continued"] > row["trees_multi"]
            or (m == "axis" and (row["multi"] or row["two_nominees"]))
            or (estimator(m, 0).stop and row["nonpositive"])):
        raise ValueError("Inconsistent level statistics")


def comparisons(tasks):
    loss = tasks.pivot(index="task", columns="model", values="logloss")
    if set(loss.columns) != set(ARMS) or not np.isfinite(loss).all().all():
        raise ValueError("Incomplete task scores")
    effects = []
    for left, right in COMPARISONS:
        a = bench.previous.paired(loss[left], loss[right], .95)
        b = bench.previous.paired(loss[left], loss[right], 1-.05/len(COMPARISONS))
        effects.append(dict(model=left, reference=right, tasks=len(loss), **a,
                            adjusted_level=b["level"], adjusted_low=b["low"], adjusted_high=b["high"]))
    return pd.DataFrame(effects)


def tables(rows):
    if [(r["task"], r["seed"], r["model"]) for r in rows] != jobs():
        raise ValueError("Missing or unordered measurements")
    levels, records = [], []
    for r in rows:
        validate(r, config()["splits"][r["task"]][str(r["seed"])])
        records.append({k: r[k] for k in FIELDS})
        for i, (n, multi, cont, both, nonpositive) in enumerate(r["per_level"], 1):
            levels.append(dict(task=r["task"], seed=r["seed"], model=r["model"], depth=i,
                               selected=n, unfilled=r["rounds"]-n, multi=multi, continued=cont,
                               one_nominee=n-both, two_nominees=both, nonpositive=nonpositive))
    frame = pd.DataFrame(records)
    frame["multi_rate"] = frame.multi/frame.levels.replace(0, np.nan)
    frame["continued_share"] = frame.continued/frame.multi.replace(0, np.nan)
    frame["unused_rate"] = frame.unfilled/(DEPTH*frame.rounds)
    rules = {k: "max" if k == "error" else "mean" for k in frame if k not in ("task", "seed", "model")}
    tasks = frame.groupby(["task", "model"], as_index=False).agg(rules)
    tasks["rank"] = tasks.groupby("task").logloss.rank()
    means = tasks.groupby("model", as_index=False).agg(dict(rules, rank="mean"))
    return dict(splits=frame, tasks=tasks, means=means, levels=pd.DataFrame(levels),
                effects=comparisons(tasks))


if __name__ == "__main__":
    source.run(OUT, signature, jobs, fit, tables)
