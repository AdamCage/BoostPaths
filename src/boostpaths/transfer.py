"""Experiment 005. Predict refit dispersion without the target table or engine."""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor

from . import cohorts, engines

_BASE = ("score", "distance", "shap", "bag")
_SUPPORT = _BASE + ("leaves",)
METHODS = {
    "score": ("score",),
    **{name: ("score", name) for name in ("distance", "shap", "bag", "order", "leaves")},
    "base": _BASE, "support": _SUPPORT, "full": _SUPPORT + ("order",),
    "permuted": _SUPPORT + ("shuffle",),
}
WIDTH = dict(score=4, distance=2, shap=5, bag=8, order=14, leaves=7, shuffle=14)
KEYS = ("dataset", "algorithm", "n_train", "replicate")
HEADER = (*KEYS, "row", "instability", *METHODS)


def panels(cfg):
    return list(product(cfg["datasets"], cfg["algorithms"], cfg["sizes"], range(cfg["replicates"])))


def panel_file(out, key):
    return out / "panels" / ("-".join(map(str, key)) + ".npz")


def source_keys(cfg, key):
    """Keep n and split fixed, exclude both held-out axes independently."""
    dataset, engine, n, rep = key
    return [(d, a, n, rep) for d in cfg["datasets"] for a in cfg["algorithms"]
            if d != dataset and a != engine]


def sampling(cfg, key, total):
    dataset, _, n, rep = key
    root = np.random.SeedSequence([cfg["seed"], cfg["datasets"].index(dataset), rep])
    split, resampling, fitting, shuffle = root.spawn(4)
    q, b = cfg["queries"], cfg["refits"]
    if q + n > total or b < 4 or b % 2:
        raise ValueError("Check sample sizes or number of refits")
    idx = np.random.default_rng(split).permutation(total)
    rows = np.random.default_rng(resampling).integers(n, size=(b, n))
    seeds = fitting.generate_state(b + 1)
    return idx[q:q+n], idx[:q], rows, seeds, int(shuffle.generate_state(1)[0])


def _build(task):
    cfg, out, key = task
    dataset, engine, _, _ = key
    X, y = cohorts.load(dataset)
    tr, te, rows, seeds, shuffle = sampling(cfg, key, len(X))
    train, labels, query = X[tr], y[tr], X[te]
    model = engines.fit(engine, train, labels, seeds[0], iterations=cfg["iterations"])
    blocks = engines.blocks(engine, model, train, query, shuffle)
    logits = []
    for idx, seed in zip(rows, seeds[1:], strict=True):
        fitted = engines.fit(engine, train[idx], labels[idx], seed, iterations=cfg["iterations"])
        logits.append(engines.margin(engine, fitted, query))
    path = panel_file(out, key)
    with path.with_suffix(".tmp").open("xb") as file:
        np.savez_compressed(file, train=tr, query=te, logits=np.stack(logits), **blocks)
    path.with_suffix(".tmp").replace(path)
    return key


def ranks(array):
    x = np.asarray(array, dtype=float)
    if x.ndim not in (1, 2) or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite non-empty rank inputs")
    return (rankdata(x, axis=0, method="average") - .5) / len(x)


def ranked_blocks(blocks, q):
    out = {}
    for name, width in WIDTH.items():
        if blocks[name].shape != (q, width):
            raise ValueError(f"Unexpected shape of {name}")
        out[name] = ranks(blocks[name])
    return out


def dispersion(cfg, logits):
    if logits.shape != (cfg["refits"], cfg["queries"]) or not np.isfinite(logits).all():
        raise ValueError("Invalid reference predictions")
    return logits.std(axis=0, ddof=1)


def _predict(cfg, out, key, blocks):
    """Learn only on source SD ranks. The target argument has no refit labels."""
    target = ranked_blocks(blocks, cfg["queries"])
    rows, y = [], []
    for source in source_keys(cfg, key):
        with np.load(panel_file(out, source), allow_pickle=False) as data:
            rows.append(ranked_blocks(data, cfg["queries"]))
            y.append(ranks(dispersion(cfg, data["logits"])))
    train = {b: np.vstack([r[b] for r in rows]) for b in WIDTH}
    y = np.concatenate(y)
    seed = int(np.random.SeedSequence([cfg["seed"], key[2], key[3], 5]).generate_state(1)[0])
    result = {}
    for method, names in METHODS.items():
        reg = ExtraTreesRegressor(n_jobs=1, random_state=seed, **cfg["regressor"])
        reg.fit(np.column_stack([train[b] for b in names]), y)
        result[method] = reg.predict(np.column_stack([target[b] for b in names]))
    return result


def predict_external(blocks, algorithm, replicate):
    """For 006, use all four public tables, still excluding the requested engine."""
    cfg = json.loads(Path("experiments/005.json").read_text(encoding="utf-8"))
    if algorithm not in cfg["algorithms"] or replicate not in range(cfg["replicates"]):
        raise ValueError("Unknown algorithm or split")
    return _predict(cfg, Path("results/005"), (None, algorithm, 700, replicate), blocks)


def _score(task):
    cfg, out, key = task
    with np.load(panel_file(out, key), allow_pickle=False) as data:
        scores = _predict(cfg, out, key, {name: data[name] for name in WIDTH})
        truth = dispersion(cfg, data["logits"])
    return key, np.column_stack([truth, *scores.values()])


def run(config, out, jobs):
    from .transfer_metrics import evaluate, summarize, write_metrics
    (out / "panels").mkdir()
    tasks = [(config, out, key) for key in panels(config)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, key in enumerate(pool.map(_build, tasks), 1):
            if i % 8 == 0:
                print(f"Reference {i}/{len(tasks)}", flush=True)
        with (out / "scores.csv").open("x", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(HEADER)
            for i, (key, numbers) in enumerate(pool.map(_score, tasks), 1):
                writer.writerows((*key, j, *row) for j, row in enumerate(numbers.tolist()))
                if i % 8 == 0:
                    print(f"Predictions {i}/{len(tasks)}", flush=True)
    records = evaluate(config, out)
    write_metrics(records, out)
    return summarize(config, records)


def verify(config, out):
    from .transfer_metrics import evaluate, summarize, write_metrics
    records = evaluate(config, out)
    write_metrics(records, out, check=True)
    return summarize(config, records)
