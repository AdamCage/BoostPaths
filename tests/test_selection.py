from itertools import permutations

import numpy as np
import pytest

from boostpaths import engines
from boostpaths.selection import (
    ALGORITHMS, contrasts, curvature, estimate, training_pairs, training_stats,
)
from boostpaths.worlds import generate, WORLDS


def test_permutation_and_shift():
    v = np.array([[.4, -.1, .2, .8], [.1, -.4, .3, -.7]])
    c = curvature(v)
    ref = np.mean([curvature(v[:, p])["C"] for p in permutations(range(4))])
    assert c["Cpi"] == pytest.approx(ref)
    assert curvature(v + 1)["Cpi"] == pytest.approx(ref)
    assert c["residual"] == pytest.approx(c["C"]-ref)


def test_all_pairs_and_duplicate_exclusion():
    rows = [dict(world="w", rep=0, engine="a", profile="p", size=1000, start=i,
                 fingerprint=str(j), C=i, Cpi=4-i, residual=2*i-4, risk=i, test=i+1.,
                 train=.1+1e-4*i, leaves=n)
            for i, (n, j) in enumerate([(100, 1), (98, 2), (99, 3), (100, 1), (95, 4)])]
    assert training_pairs(rows, .0005) == [(0, 1), (0, 2), (1, 2)]
    out = list(contrasts(rows))[0]
    assert out["C_test"] == pytest.approx(-4/3)
    assert out["Cpi_test"] == pytest.approx(4/3)
    assert out["unique"] == 4
    rows[0]["test"] = -1.e3
    assert training_pairs(rows, .0005) == [(0, 1), (0, 2), (1, 2)]
    assert list(contrasts(rows[:1]))[0]["C_test"] is None


def test_history_weighting():
    rows = [dict(world=w, x=i) for i, w in enumerate(WORLDS) for _ in range(i+1)]
    report = estimate(rows, "x", 123)
    assert report["mean"] == report["low"] == report["high"] == 1
    assert estimate(rows[1:], "x", 123) is None


@pytest.mark.parametrize("engine", ALGORITHMS)
def test_matches_tree_dump(engine):
    if engine == "lightgbm":
        pytest.importorskip("lightgbm")
    t = generate("linear", 300, 555)
    m = engines.fit(engine, t.X, t.y, 100)
    stats = training_stats(engine, m, t.X, t.y)
    path = engines.prediction_path(engine, m, t.X)
    assert stats["C"] == pytest.approx(curvature(path.increments)["C"], abs=1e-12)
    if engine == "lightgbm":
        assert stats["leaves"] == sum(n["num_leaves"] for n in m.dump_model()["tree_info"])
