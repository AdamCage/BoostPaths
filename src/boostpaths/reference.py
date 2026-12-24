"""Post-hoc sensitivity to the number of reference refits, with frozen forecasts."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from .instability import METHODS, _margin, _seed
from .metrics import recall
from .worlds import WORLDS, generate


ORIGINAL = Path("results/001")


def _draws(config, rep):
    base = json.loads(Path("experiments/001.json").read_bytes())
    world, n = config["world"], config["n_train"]
    seq = np.random.SeedSequence([base["seed"], WORLDS.index(world), n, rep]).spawn(3)[1]
    data_seed, query_seed, _, _, old_boot = seq.spawn(5)
    train = generate(world, n, _seed(data_seed), n_high=base["credit_high"])
    query = generate(world, base["queries"], _seed(query_seed), segment="high")

    def fit(stream):
        boot, algo = stream.spawn(2)
        ids = np.random.default_rng(boot).integers(n, size=n)
        model = CatBoostClassifier(**base["model"], random_seed=_seed(algo),
                                   allow_writing_files=False, verbose=False, thread_count=1)
        model.fit(train.X[ids], train.y[ids])
        return _margin(model, query.X)

    with np.load(ORIGINAL / "panels" / f"{world}-{n}-{rep}.npz") as prior:
        np.testing.assert_allclose(fit(old_boot.spawn(1)[0]), prior["ref_b"][0], rtol=0, atol=1e-12)
    series = np.random.SeedSequence([config["seed"], rep]).spawn(2)
    return np.array([[fit(s) for s in group.spawn(max(config["reference_sizes"]))]
                     for group in series])


def _evaluate(config, draws):
    base = json.loads(Path("experiments/001.json").read_bytes())
    n, world = config["n_train"], config["world"]
    expected = (base["replicates"], 2, max(config["reference_sizes"]), base["queries"])
    if draws.shape != expected or not np.isfinite(draws).all():
        raise ValueError("Invalid reference replications")
    rows = []
    for rep, samples in enumerate(draws):
        item = {"replicate": rep}
        for size in config["reference_sizes"]:
            a, b = np.std(samples[:, :size], axis=1, ddof=1)
            item[f"overlap_{size}"] = recall(a, b)
        target = samples.reshape(-1, base["queries"]).std(axis=0, ddof=1)
        with np.load(ORIGINAL / "panels" / f"{world}-{n}-{rep}.npz") as prior:
            for name in METHODS:
                item[name] = recall(target, prior[name])
            item["old_reference"] = recall(target, prior["ref_b"].std(axis=0, ddof=1))
        rows.append(item)
    means = {k: float(np.mean([row[k] for row in rows])) for k in rows[0] if k != "replicate"}
    return rows, means


def run(config, out, jobs):
    base = json.loads(Path("experiments/001.json").read_bytes())
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_draws, config, rep) for rep in range(base["replicates"])]
        raw = np.stack([f.result() for f in futures])
    np.savez_compressed(out / "reference.npz", logits=raw)
    rows, means = _evaluate(config, raw)
    with (out / "sensitivity.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return means


def check(config, out, record):
    with np.load(out / "reference.npz") as data:
        rows, means = _evaluate(config, data["logits"])
    with (out / "sensitivity.csv").open(encoding="utf-8") as file:
        saved = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(file)]
    if saved != rows or means != record["outcome"]:
        raise ValueError("Reference sensitivity mismatch")
