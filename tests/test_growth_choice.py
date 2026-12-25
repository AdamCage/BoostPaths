from itertools import product

import pytest

from boostpaths.growth_choice import PROFILES, SIZES, interaction, fit_regime
from boostpaths.worlds import generate


def test_paired_difference_of_differences():
    panel = []
    for i, p, n in product([1, 2], PROFILES, SIZES):
        x = i * (n//100) * (1 if p == "free" else 2 if p == "bounded" else 1000)
        panel.append(dict(rep=i, world="w", profile=p, size=n, C_test=x, C_risk=x, Cpi_test=x,
                          residual_test=x, random_test=x))
    assert [row["C_test"] for row in interaction(panel)] == [27, 54]


def test_bounded_vs_free():
    pytest.importorskip("lightgbm")
    t = generate("linear", 300, 9)
    a, b = [fit_regime("lightgbm", t.X, t.y, 100, p).params.copy() for p in PROFILES[:2]]
    assert a.pop("max_depth") == 4 and b.pop("max_depth") == -1
    assert a == b


def test_missing_iteration_preserves_realized_path():
    pytest.importorskip("lightgbm")
    from boostpaths.growth_choice import actual_stats
    t = generate("interaction", 3000, 23011200)
    X, y = t.X[:300], t.y[:300]
    model = fit_regime("lightgbm", X, y, 23011214, "conservative")
    result = actual_stats(model, X, y)
    assert result["trees"] == model.num_trees() == 99
    z = model.predict(X, raw_score=True, num_threads=1)
    assert result["Cpi"] == pytest.approx(2*(result["energy"]-(z*z).mean()/99))
