"""Development selection with exact training-reference agreement and repeated fits."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
import gzip
import json
from pathlib import Path

from research.tail096 import run as prev
from research.compact087 import run as old
from boostpaths.tail import TailBoost, collapse, factor_prefixes, solve_prefixes, train_path, tune
from boostpaths.pathcontrast import path_weights
from boostpaths.retention import agreement, retention, select_rows, smooth
import numpy as np
import pandas as pd

OUT = Path("results/097")
GRID = [(0., 0.), (.1, 0.), (.35, 0.), (1., 0.), (0., .05), (0., .15), (.1, .05), (.35, .15)]
TEMPS = (.5, 1.)


def pilot_path(path, mass):
    """Reuse the fitted structure. Each treatment owns its numerical tables."""
    fitted = copy(path)
    fitted.steps_ = []
    for step in path.steps_[:len(mass)]:
        s = copy(step)
        s.tree = copy(step.tree)
        s.tree.values = step.tree.values.copy()
        s.challenger = copy(step.challenger)
        fitted.steps_.append(s)
    fitted.n_estimators_ = len(mass)
    return collapse(fitted, mass)


def scenarios(curves, traces, val_y):
    rounds, weights = path_weights(curves, len(val_y))
    yield 0., weights, [np.eye(1, n, k=n-1)[0] for n in rounds]
    for temp in TEMPS:
        w, _, _ = solve_prefixes(curves, traces, val_y, .5, temp)
        yield temp, *factor_prefixes(w, list(map(len, curves)), .99)


def scores(model, x, test, yt, d):
    logits = model.decision_function(test)
    row = prev.pilot.metrics(logits, yt)
    if d is not None:
        sample = test[:old.a.N_TEST]
        bases, values = zip(*(model.explain(sample, reference=ref, groups=d.groups)
                              for ref in x[d.background]))
        phi = np.mean(values, axis=0)
        np.testing.assert_allclose(np.mean(bases)+phi.sum(axis=1), logits[:len(sample)], atol=1e-10)
        changes = old.a.deletion(model.decision_function, logits[:len(sample)], sample, x, d, phi)
        row.update(fraction90=old.a.compactness(phi)[0], masking=old.a.mask_scores(changes)[0],
                   phi=phi.tolist())
    return row


def work(job):
    panel, task, seed = job
    if panel == "accuracy":
        x, y, test, yt, train, val = prev.data(task, seed)
        d = None
    else:
        (x, y, test, yt, d), _ = old.inputs(task)
        train, val = old.source.inner_split(x, seed)
    model = TailBoost(random_state=seed, independent=False, large=False)
    curves, traces = tune(model, x, y, train, val)
    configs = list(scenarios(curves, traces, y[val]))
    del traces
    paths = []
    for i in range(len(curves)):
        n = max(len(p[i]) for _, _, p in configs)
        path, _ = train_path(model._path(i, n), x, y)
        paths.append(path)
    rows = []
    selected = select_rows(x)
    model.n_features_in_ = x.shape[1]
    model.classes_ = np.arange(2)
    for temp, weights, conditional in configs:
        model.weights_ = weights
        model.estimators_ = [pilot_path(path, mass) for path, mass in zip(paths, conditional, strict=True)]
        if temp:
            score, signal = agreement(model.estimators_, selected)
        for k, (strength, power) in enumerate(GRID if temp else GRID[:1]):
            keep = np.ones(x.shape[1])
            if k:
                model.estimators_ = [pilot_path(path, mass) for path, mass in zip(paths, conditional, strict=True)]
                keep = retention(score, signal, strength, power)
                smooth(model.estimators_, selected, keep)
            row = scores(model, x, test, yt, d)
            rows.append(dict(panel=panel, task=task, seed=seed, temperature=temp, disagreement=strength,
                             shrink=power, keep=float(keep.mean()), **row))
    return rows


def summary(rows):
    frame = pd.DataFrame(rows)
    keys = ["temperature", "disagreement", "shrink"]
    metrics = ["logloss", "brier", "auc", "keep"]
    acc = frame[frame.panel == "accuracy"].groupby(keys)[metrics]
    if len(acc) != 17 or not (acc.size() == 53).all():
        raise ValueError("Missing pilot scores")
    stats = acc.mean()
    explain = []
    grouped = frame[frame.panel == "explain"].groupby([*keys, "task"])
    for key, sub in grouped:
        if set(sub.seed) != set(old.SEEDS) or len(sub) != 2:
            raise ValueError("Missing pair of explanations")
        overlap, signed, n = old.a.stability(*(np.asarray(r) for r in sub.phi))
        explain.append(dict(zip([*keys, "task"], key, strict=True),
                            fraction90=sub.fraction90.mean(), masking=sub.masking.mean(),
                            top3=overlap, signed=signed, count=n, test=sub.logloss.mean()))
    expl = pd.DataFrame(explain)
    if len(expl) != 17*20 or not (expl["count"] == 32).all():
        raise ValueError("Incomplete task rows")
    stats = stats.join(expl.groupby(keys).mean(numeric_only=True)).reset_index()
    stats["cost"] = stats.fraction90 - stats.top3 - stats.masking
    stats["eligible"] = (stats.temperature > 0) & (
        stats.logloss <= stats[stats.temperature > 0].logloss.min()+.0005)
    stats = stats.sort_values(["eligible", "cost", "logloss"], ascending=[False, True, True])
    return stats, expl


def jobs():
    previous = pd.read_csv("results/093/tasks.csv")
    order = previous[previous.model == "compact_six"].sort_values("fit_cpu", ascending=False)
    tasks = [("explain", t, int(s)) for t in order.task for s in old.SEEDS]
    return tasks + [("accuracy", t, s) for t, s, flag in prev.jobs() if not flag]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    file = OUT/"runs.jsonl.gz"
    if args.build or args.replay:
        prev.pilot.warm()
        with ProcessPoolExecutor(args.workers, initializer=prev.pilot.warm) as pool:
            futures = [pool.submit(work, job) for job in jobs()]
            for i, done in enumerate(as_completed(futures)):
                done.result()
                if (i+1) % 10 == 0:
                    print(i+1, len(futures), flush=True)
            actual = [r for f in futures for r in f.result()]
        blob = b"".join((json.dumps(r, sort_keys=True, allow_nan=False)+"\n").encode() for r in actual)
        if args.build:
            file.write_bytes(gzip.compress(blob, mtime=0))
        elif blob != gzip.decompress(file.read_bytes()):
            raise ValueError("Replay mismatch")
    with gzip.open(file, "rt") as src:
        rows = list(map(json.loads, src))
    stats, expl = summary(rows)
    for name, df in (("means", stats), ("stability", expl)):
        path = OUT/(name+".csv")
        blob = df.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        if args.build:
            path.write_bytes(blob)
        elif blob != path.read_bytes():
            raise ValueError("Different summary")
    print(stats.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
