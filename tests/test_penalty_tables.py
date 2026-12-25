"""Reproduce the 052–053 tables from the released CSVs, without study code."""
import csv
import gzip
from itertools import combinations, product
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "results"
WORLDS = ("consumer", "business", "proxy")
HORIZONS = ("stationary", "shift", "joint")
METHODS = ("lightgbm", "path", "weak", "zero", "shuffle", "l2",
           "catboost", "xgboost", "sklearn")
MODES = ("fixed", "selected")
SIZES = (1000, 3000, 5000, 10000)
PERIODS = ("train", "validation", "test", "holdout")
KEYS = ("source", "window", "repeat", "horizon", "n", "mode", "method")
FIELDS = ("rounds", *(p + "_loss" for p in PERIODS), *(p + "_auc" for p in PERIODS),
          *(p + "_brier" for p in PERIODS),
          "S", "D", "future", "auc_gap", "auc_sd", "train_C", "holdout_C",
          "holdout_Cpi", "constant")
WINDOWS = {"sba": 14, "prosper": 2}
EXCLUDED = ("sba", 12, 2, 1000)


def _read(file):
    with (gzip.open if file.suffix == ".gz" else open)(
            file, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def _key(row, keys):
    return tuple(int(row[k]) if k in {"window", "repeat", "n"} else row[k] for k in keys)


def _table(file, keys):
    records = {}
    for r in _read(file):
        key = _key(r, keys)
        assert key not in records, (file, key)
        records[key] = [float(r[k]) for k in FIELDS]
    return records


def _expected_keys(simulation):
    sources = {w: 48 for w in WORLDS} if simulation else WINDOWS
    for source, windows in sources.items():
        for w, r, h, n, mode, method in product(
                range(windows), range(1 if simulation else 4),
                HORIZONS if simulation else ("real",), SIZES, MODES, METHODS):
            if (source, w, r, n) != EXCLUDED:
                yield source, w, r, h, n, mode, method


def _runs(folder, simulation):
    rows = _table(folder / "runs.csv.gz", KEYS)
    assert rows.keys() == set(_expected_keys(simulation))
    data = np.asarray(list(rows.values()))
    assert np.isfinite(data).all()
    a = dict(zip(FIELDS, data.T, strict=True))
    for p in PERIODS:
        assert np.all(a[p + "_loss"] >= 0)
        assert np.all((0 <= a[p + "_auc"]) & (a[p + "_auc"] <= 1))
        assert np.all((0 <= a[p + "_brier"]) & (a[p + "_brier"] <= 1))
    assert np.all((0 <= a["constant"]) & (a["constant"] <= 1))
    assert np.all(a["train_C"] >= 0) and np.all(a["holdout_C"] >= 0)
    # C <= 4 * sum((v-mean(v))^2) = 2 Cpi for any tail.
    assert np.all(a["holdout_C"] <= 2 * a["holdout_Cpi"] + 1e-10)
    for metric, field in (("_loss", "S"), ("_auc", "auc_sd")):
        # Pairwise differences yield population SD without centering.
        pairwise = sum((a[i + metric] - a[j + metric])**2
                       for i, j in combinations(PERIODS, 2))
        np.testing.assert_allclose(a[field], np.sqrt(pairwise) / 4, atol=1e-10, rtol=0.)
    future = a["holdout_loss"] - a["test_loss"]
    for field, expected in (("future", future), ("D", abs(future)),
                            ("auc_gap", a["train_auc"] - a["holdout_auc"])):
        np.testing.assert_allclose(a[field], expected, atol=1e-10, rtol=0.)

    idx = FIELDS.index
    for (s, w, r, h, n, mode, m), v in rows.items():
        if mode == "fixed":
            assert v[idx("rounds")] == 80
            continue
        assert v[idx("rounds")] in (10, 20, 40, 60, 80)
        fixed = rows[s, w, r, h, n, "fixed", m]
        assert v[idx("validation_loss")] <= fixed[idx("validation_loss")] + 1e-10
        if v[idx("rounds")] == 80:
            np.testing.assert_allclose(v, fixed, rtol=0., atol=1e-10)
    if simulation:
        # Following label or covariate shifts must not change earlier cohorts.
        early = [idx(k) for k in FIELDS if k.startswith(("train_", "validation_", "test_"))]
        for h in ("shift", "joint"):
            observed = np.asarray([v for k, v in rows.items() if k[3] == h])
            reference = np.asarray([rows[k[:3] + ("stationary",) + k[4:]]
                                    for k in rows if k[3] == h])
            np.testing.assert_allclose(observed[:, [0] + early], reference[:, [0] + early],
                                       rtol=0., atol=1e-10)
        # Shift and joint share the entire holdout feature matrix.
        for field in ("holdout_C", "holdout_Cpi"):
            for k, v in rows.items():
                if k[3] == "joint":
                    other = rows[k[:3] + ("shift",) + k[4:]]
                    assert abs(v[idx(field)] - other[idx(field)]) <= 1e-10
    return rows


def _compare_means(file, keys, expected):
    found = _table(file, keys)
    assert found.keys() == expected.keys()
    for k in found:
        np.testing.assert_allclose(found[k], expected[k], atol=1e-10, rtol=0.,
                                   err_msg=f"{file.name} {k}")


def _contrasts(rows, world):
    def series(method, n=1000):
        return np.array([rows[world, w, 0, "shift", n, "fixed", method] for w in range(48)])

    path = series("path")
    delta = path - series("lightgbm")
    s = FIELDS.index("S")
    return np.column_stack([
        *(delta[:, FIELDS.index(k)] for k in ("S", "D", "holdout_loss", "holdout_auc",
                                              "holdout_C")),
        (path - series("zero"))[:, s],
        (path - series("shuffle"))[:, s],
        delta[:, s] - (series("path", 10000) - series("lightgbm", 10000))[:, s],
    ])


def _intervals(folder, rows):
    rng = np.random.default_rng(520051)
    replications = np.zeros((20000, 8))
    estimates = []
    for world in WORLDS:
        contrasts = _contrasts(rows, world)
        estimates.append(contrasts.mean(axis=0))
        index = rng.integers(48, size=(20000, 48))
        # One vector of eight contrasts per history, all sampled together.
        for start in range(0, 20000, 500):
            block = slice(start, start + 500)
            replications[block] += contrasts[index[block]].mean(axis=1) / 3
    tail = .05 / (2 * 8)
    bounds = np.quantile(replications, [tail, 1 - tail], axis=0, method="linear")
    records = list(_read(folder / "intervals.csv"))
    assert len(records) == len({r["contrast"] for r in records}) == 8
    reported = [[float(r[k]) for k in ("delta", "lower", "upper")] for r in records]
    expected = np.vstack((np.mean(estimates, axis=0), bounds)).T
    np.testing.assert_allclose(reported, expected, atol=1e-10, rtol=0.)


def test_052_runs_means_and_simultaneous_intervals():
    folder = ROOT / "052"
    rows = _runs(folder, simulation=True)
    assert len(rows) == 31104
    means = {}
    for key in product(HORIZONS, SIZES, MODES, METHODS):
        means[("sim",) + key] = np.mean(
            [rows[(s, w, 0) + key] for s, w in product(WORLDS, range(48))], axis=0)
    _compare_means(folder / "means.csv", ("source",) + KEYS[3:], means)
    _intervals(folder, rows)


@unittest.skipUnless((ROOT / "053").is_dir(), "Stage 053 tables not yet published")
def test_053_runs_window_means_and_source_means():
    folder = ROOT / "053"
    calendar = list(_read(folder / "sampling.csv"))
    assert len(calendar) == 256
    valid = set()
    for r in calendar:
        key = _key(r, ("source", "window", "repeat", "n"))
        assert key not in valid
        valid.add(key)
        n, events, groups = key[-1], int(r["events"]), int(r["groups"])
        assert 0 < groups <= n and 0 <= events < n
        assert abs(float(r["rate"]) - events / n) <= 1e-10
        assert int(r["eligible"]) == int(events > 0) == int(key != EXCLUDED)
    assert valid == {(s, w, r, n) for s, count in WINDOWS.items()
                     for w, r, n in product(range(count), range(4), SIZES)}
    rows = _runs(folder, simulation=False)
    assert len(rows) == 4590
    windows, means = {}, {}
    for s, count in WINDOWS.items():
        for key in product(("real",), SIZES, MODES, METHODS):
            for w in range(count):
                group = [rows[(s, w, r) + key] for r in range(4)
                         if (s, w, r, key[1]) != EXCLUDED]
                windows[(s, w) + key] = np.mean(group, axis=0)
            means[(s,) + key] = np.mean([windows[(s, w) + key] for w in range(count)], axis=0)
    _compare_means(folder / "windows.csv", KEYS[:2] + KEYS[3:], windows)
    _compare_means(folder / "means.csv", ("source",) + KEYS[3:], means)
