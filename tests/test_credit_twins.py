"""Independent checks for 016 including the oracle calculation and the trace."""
from collections import defaultdict
import csv
from itertools import product
from math import prod
from pathlib import Path

import numpy as np
import pytest

from boostpaths import credit_twins as study
from boostpaths.cli import sha

ROOT = Path("results/016")
CFG = study.read(Path("experiments/016.json"))


def rows(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_snapshot_and_recorded_sizes():
    manifest = study.read(ROOT / "manifest.json")
    lock = ROOT / "protocol.lock.json"
    assert sha(lock) == manifest["protocol_lock_sha256"]
    assert study.snapshot()[1]["protocol_sha256"] == manifest["protocol_sha256"]
    assert all(sha(ROOT / k) == v for k, v in manifest["files"].items())
    assert manifest["sizes"] == dict(history=3, elevated=109, pairs=128,
                                     predictions=2304, traces=1800)
    for name, count in manifest["sizes"].items():
        assert len(rows(name)) == count


def test_support_and_scenarios():
    a, b, same = study.twins(CFG)
    np.testing.assert_array_equal(a.X, b.X)
    assert np.all((40 <= a.revenue) & (b.revenue <= 400))
    for sample in (a, b, same):
        np.testing.assert_array_equal(sample.X[:, 0], sample.amount/sample.revenue)
        np.testing.assert_array_equal(sample.X[:, 1], (sample.debt+sample.amount)/sample.revenue)
        np.testing.assert_allclose(sample.X[:, 2], sample.debt/sample.revenue)
    assert np.all(same.X[:, :2] > a.X[:, :2])
    np.testing.assert_array_equal(a.X[:, 2:], same.X[:, 2:])
    np.testing.assert_array_equal(a.p, study.scaled_probability(a, 2))
    np.testing.assert_allclose(2*a.p/(1+a.p), study.scaled_probability(b, 2))
    assert np.all(same.p > a.p)
    for line in rows("history"):
        train = study.generate("credit", 3000, CFG["train_seed"], n_high=int(line["n_high"]))
        analog = (abs(train.X[:, 0]-.2) <= .02) & (abs(train.X[:, 2]-.2) <= .02)
        assert int(line["near_ratios"]) == analog.sum()
        for value in [25, 50]:
            window = abs(train.amount-value) <= 2.5
            assert int(line[f"near_{value}"]) == window.sum()
            assert int(line[f"joint_{value}"]) == (window & analog).sum()


def test_conditional_bayes_error_by_total_variation():
    assert study.oracle_error([], []) == .5
    assert study.oracle_error([.3], [.8]) == pytest.approx(.25)
    assert study.oracle_error([0, 1], [1, 0]) == 0
    history = rows("history")
    elevated = [r for r in rows("elevated") if r["n_high"] == "9"]
    assert len(elevated) == 9
    p, q = ([float(r[t]) for r in elevated] for t in ("p0", "p1"))

    def mass(probs, outcome):
        return prod(x if y else 1-x for x, y in zip(probs, outcome, strict=True))

    tv = sum(abs(mass(p, y)-mass(q, y)) for y in product([0, 1], repeat=9)) / 2
    expected = (1-tv) / 2
    assert expected == pytest.approx(study.oracle_error(p, q))
    assert expected == pytest.approx(float(history[1]["bayes_error"]))
    assert float(history[1]["lower"]) <= expected <= float(history[1]["upper"])
    assert history[2]["bayes_error"] == ""


def test_pair_errors_and_example_trace():
    pairs = rows("pairs")
    traces = defaultdict(list)

    def key(r):
        return r["n_high"], r["world"], r["algorithm"]

    for r in rows("traces"):
        for stem in ("leaf", "step", "raw"):
            assert r[stem+"_first"] == r[stem+"_twin"]
        traces[key(r)].append(r)

    assert len(traces) == 18
    seen = set()
    for r in rows("predictions"):
        pair = int(r["pair"])
        k = key(r)
        assert (k, pair) not in seen
        seen.add((k, pair))
        p = pairs[pair]
        q = float(r["q25"])
        assert q == float(r["q50_twin"])
        low, high = float(p["p25"]), float(p["p50_"+r["world"]])
        mae = (abs(low-q) + abs(high-q)) / 2
        assert mae == pytest.approx(float(r["pair_mae"]))
        assert mae >= (high-low) / 2 - 1e-14
        if not pair:
            panel = traces[k]
            assert [int(t["tree"]) for t in panel] == list(range(1, 101))
            assert sum(t["leaf_first"] != t["leaf_same"] for t in panel) == int(r["changed_trees_same"])
            for name, target in [("first", q), ("same", float(r["q50_same"]))]:
                cumulative = np.cumsum([float(t["step_"+name]) for t in panel])
                np.testing.assert_allclose(cumulative, [float(t["raw_"+name]) for t in panel],
                                           rtol=0, atol=2e-5 if k[-1]=="xgboost" else 1e-10)
                assert 1/(1+np.exp(-float(panel[-1]["raw_"+name]))) == pytest.approx(target, abs=1e-6)


@pytest.mark.parametrize("algorithm", CFG["algorithms"])
def test_inspect_exercises_all_models(algorithm):
    pytest.importorskip(algorithm)
    cfg = {**CFG, "n_pairs": 8}
    a, b, same = study.twins(cfg)
    train, labels, *_ = study.history(cfg, 9, a, b)
    model = study.engines.fit(algorithm, train.X, labels, cfg["model_seed"], iterations=8)
    path, (u, v, w) = study.inspect(algorithm, model, a, b, same, 8)
    np.testing.assert_array_equal(u, v)
    assert np.any(w != u)
    assert path.raw.shape == (24, 8)
