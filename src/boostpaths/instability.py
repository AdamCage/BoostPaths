"""Paired independent calibration and evaluation problems for experiment 001."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path

from catboost import CatBoostClassifier
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .features import build_features
from .worlds import WORLDS, generate


_COMBINED = ("score", "bag", "leaves", "distance")
METHODS = {
    "score": ("score",),
    "tail": ("score", "tail"),
    "bag": ("score", "bag"),
    "order": ("score", "order"),
    "shuffle": ("score", "shuffle"),
    "leaves": ("score", "leaves"),
    "combined": _COMBINED,
    "full": _COMBINED + ("order",),
    "permuted": _COMBINED + ("shuffle",),
}
KEYS = ("world", "n_train", "replicate")
HEADER = (*KEYS, "row", "instability", *METHODS)


def panels(config):
    return [(world, size, rep) for world in config["worlds"]
            for size in config["sizes"] for rep in range(config["replicates"])]


def _seed(stream):
    return int(stream.generate_state(1)[0])


def _margin(model, x):
    return model.predict(x, prediction_type="RawFormulaVal", thread_count=1)


def _problem(config, world, n, stream):
    """Only X and the reference model enter feature construction."""
    data_seed, query_seed, fit_seed, perm_seed, resampling = stream.spawn(5)
    train = generate(world, n, _seed(data_seed),
                     n_high=config["credit_high"] if world == "credit" else 0)
    query = generate(world, config["queries"], _seed(query_seed),
                     segment="high" if world == "credit" else "standard")

    def fit(seed, rows):
        return CatBoostClassifier(**config["model"], random_seed=seed, verbose=False,
                                  allow_writing_files=False, thread_count=1).fit(
                                      train.X[rows], train.y[rows])

    reference = fit(_seed(fit_seed), slice(None))
    blocks = build_features(reference, train.X, query.X, seed=_seed(perm_seed))
    np.testing.assert_allclose(blocks["score"][:, 0], _margin(reference, query.X),
                               rtol=0, atol=1e-10)
    draws = []
    for iteration in resampling.spawn(config["refits"]):
        sample_seed, model_seed = iteration.spawn(2)
        rows = np.random.default_rng(sample_seed).integers(n, size=n)
        draws.append(_margin(fit(_seed(model_seed), rows), query.X))
    return blocks, np.asarray(draws)


def _panel(config, key, path):
    world, n, rep = key
    seq = np.random.SeedSequence([config["seed"], WORLDS.index(world), n, rep])
    calibration, evaluation, meta = seq.spawn(3)
    a, ref_a = _problem(config, world, n, calibration)
    b, ref_b = _problem(config, world, n, evaluation)
    if not np.isfinite(ref_a).all() or not np.isfinite(ref_b).all():
        raise ValueError(f"Nonfinite reference margins for {key}")
    target_a = ref_a.std(axis=0, ddof=1)
    forecasts = {}
    for name, blocks in METHODS.items():
        reg = ExtraTreesRegressor(**config["regressor"], n_jobs=1, random_state=_seed(meta))
        reg.fit(np.column_stack([a[k] for k in blocks]), target_a)
        forecasts[name] = reg.predict(np.column_stack([b[k] for k in blocks]))
    # One atomic file per replicate. Retain the raw ensemble logits for audit.
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file, ref_a=ref_a, ref_b=ref_b, **forecasts)
    tmp.replace(path)
    return key


def _check_archive(path, config):
    with np.load(path, allow_pickle=False) as data:
        for key in ["ref_a", "ref_b", *METHODS]:
            expected = (config["queries"],)
            if key.startswith("ref_"):
                expected = (config["refits"], *expected)
            if data[key].shape != expected or not np.isfinite(data[key]).all():
                raise ValueError(f"Invalid panel {path} field {key}")
        return np.column_stack([data["ref_b"].std(axis=0, ddof=1),
                                *[data[key] for key in METHODS]])


def run(config: dict, out: Path, jobs: int):
    if (config["queries"] < 10 or config["refits"] < 2 or jobs < 1
            or config["replicates"] < 2 or not panels(config)):
        raise ValueError("Invalid experiment size")
    cache = out / "panels"
    cache.mkdir(exist_ok=True)
    files = {key: cache / ("-".join(map(str, key)) + ".npz") for key in panels(config)}
    if len(files) != len(panels(config)):
        raise ValueError("Duplicate panels")
    todo = [(key, path) for key, path in files.items() if not path.exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(_panel, config, key, path) for key, path in todo]
            for i, future in enumerate(as_completed(futures), 1):
                print(f"{i}/{len(todo)} finished {future.result()}", flush=True)
    tmp = out / "scores.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        for key, path in files.items():
            values = _check_archive(path, config)
            for row, numbers in enumerate(values):
                writer.writerow((*key, row, *numbers.tolist()))
    tmp.replace(out / "scores.csv")
