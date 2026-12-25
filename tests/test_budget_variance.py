"""Algebra and pairing checks for the 054 precision projections."""

import numpy as np
import pytest

from boostpaths.budget_variance import DESIGNS, variance_tables


TASKS = tuple(f"source{i}" for i in range(12))
PAIR = (("a", "b"),)


def _rows(delta):
    rows = []
    for k, task in enumerate(TASKS):
        for r in range(8):
            for s in range(5):
                # Large shared variability must disappear in the paired contrast.
                base = 100. + 10 * r + 20 * s + k
                for method, loss in (("a", base + delta(k, r, s)), ("b", base)):
                    rows.append(dict(task=task, repeat=r, draw=s, method=method, logloss=loss))
    return rows


def test_nested_moments_and_designs():
    rows = _rows(lambda k, r, s: k + .5 * r + .25 * s)
    parts, plans = variance_tables(rows, TASKS, PAIR)
    assert [row["task"] for row in parts] == [*TASKS, "all"]
    # Sample variances on 0..11, 0..7, 0..4 are respectively 13, 6, 2.5.
    for row in parts:
        assert row["seed_var"] == .15625
        assert row["split_mean_var"] == 1.5
        assert row["split_var_raw"] == 1.46875
        assert row["mean_noise_raw"] == .1875
    assert parts[0]["mean"] == 2.25
    assert parts[-1]["mean"] == 7.75
    assert [(p["repeats"], p["draws"]) for p in plans] == list(DESIGNS)
    lookup = {(p["repeats"], p["draws"]): p for p in plans}
    for (r, s), row in lookup.items():
        assert row["pairs_per_task"] == r * s
        assert row["task_mean_var"] == 13.
        assert row["task_var_raw"] == 12.8125
        mc = (1.46875 + .15625 / s) / (r * 12)
        assert row["mc_se"]**2 == pytest.approx(mc)
        assert row["population_se"]**2 == pytest.approx(mc + 12.8125 / 12)
    assert lookup[8, 5]["population_var_raw"] == pytest.approx(13 / 12)
    assert lookup[40, 1]["mc_se"] < lookup[8, 5]["mc_se"]
    assert lookup[80, 1]["mc_se"] < lookup[16, 5]["mc_se"] < lookup[8, 10]["mc_se"]


def test_negative_unpooled_and_between_task_components_are_retained():
    rows = _rows(lambda k, r, s: (s - 2) + (r - 3.5 if k >= 6 else 0))
    parts, plans = variance_tables(rows, TASKS, PAIR)
    assert parts[0]["split_var_raw"] == -.5
    assert parts[0]["split_var"] == 0.
    assert parts[-1]["split_var"] == 2.5  # max after averaging, not 2.75
    for row in plans:
        assert row["task_var_raw"] == -.375
        assert row["task_var"] == 0.
        assert row["mc_se"] == row["population_se"]
        if (row["repeats"], row["draws"]) == (8, 5):
            assert row["population_var_raw"] == pytest.approx(0.)


def test_negative_pooled_split_keeps_raw_variance_and_finite_projected_se():
    parts, plans = variance_tables(_rows(lambda k, r, s: s), TASKS, PAIR)
    assert parts[-1]["split_var_raw"] == -.5
    assert parts[-1]["split_var"] == 0.
    plan = next(p for p in plans if (p["repeats"], p["draws"]) == (8, 10))
    assert plan["mc_var_raw"] < 0
    assert plan["mc_se"] == pytest.approx(np.sqrt(2.5 / (12 * 8 * 10)))


def test_paired_contrast_preserves_order_and_exact_determinism():
    rows = _rows(lambda k, r, s: 0.)
    for row in rows:
        row["logloss"] = .33333333 if row["method"] == "a" else .19
    pairs = (("b", "a"), ("a", "b"))
    parts, plans = variance_tables(rows, TASKS, pairs)
    assert variance_tables(reversed(rows), TASKS, pairs) == (parts, plans)
    assert variance_tables(rows, list(TASKS), [list(pair) for pair in pairs]) == (parts, plans)
    assert parts[0]["mean"] < 0
    assert parts[-1]["mean"] == -parts[12]["mean"]
    assert all(p["seed_var"] == p["mc_se"] == p["population_se"] == 0. for p in plans)


def test_incomplete_or_corrupt_pairs_are_rejected():
    rows = _rows(lambda k, r, s: 0.)
    with pytest.raises(ValueError, match="Incomplete"):
        variance_tables(rows[:-1], TASKS, PAIR)
    with pytest.raises(ValueError, match="Duplicate"):
        variance_tables(rows + rows[:1], TASKS, PAIR)
    with pytest.raises(ValueError, match="unique task"):
        variance_tables(rows, TASKS[:-1] + TASKS[:1], PAIR)
    with pytest.raises(ValueError, match="contrasts"):
        variance_tables(rows, TASKS, PAIR * 2)
    for bad in (dict(repeat=-1), dict(draw=5), dict(draw=False), dict(task="unexpected"),
                dict(logloss=np.inf), dict(logloss=np.nan), dict(logloss=-1)):
        with pytest.raises(ValueError):
            variance_tables([dict(rows[0], **bad), *rows[1:]], TASKS, PAIR)
