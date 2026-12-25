"""Checks on the archived conditional experiment and corruptions of individual blocks."""

import csv
import gzip

import pytest

from boostpaths.clone_analysis import BLOCKS, ROOT, aggregate, cell, grid, losses
from boostpaths.clone_study import design


@pytest.fixture
def baseline():
    with gzip.open(ROOT / "blocks.csv.gz", "rt") as source:
        reader = csv.DictReader(source)
        return next(grid()), [next(reader) for _ in range(BLOCKS)]


def test_endpoints_and_pairing(baseline):
    results, risks = cell(*baseline)
    assert results["shared_theory"] == results["quadratic_theory"] == 0.5
    assert results["id_disagreement"] == results["family_disagreement"] > 0
    assert results["paired_se"] > 0
    assert all(r["excess"] == 0.0 for r in risks)


@pytest.mark.parametrize(
    "change",
    [
        {"block": "1"},
        {"seed": "1"},
        {"both": "512"},
        {"different": "0"},
        {"quadratic_first": "0"},
        {"shared_signal_A": ".123"},
        {"shared_null": "NaN"},
    ],
)
def test_inconsistent_block(baseline, change):
    key, rows = baseline
    rows[0].update(change)
    with pytest.raises(ValueError):
        cell(key, rows)


def test_wrong_length(baseline):
    key, rows = baseline
    with pytest.raises(ValueError, match="missing block"):
        cell(key, rows[:-1])


def test_risk_reverses_for_fixed_scores():
    cases, risks = aggregate((ROOT / "blocks.csv.gz").read_bytes())
    assert len(cases) == 72 and len(risks) == 432
    for row in risks:
        if row["m"] == 1 or row["target"] == "null":
            assert row["excess"] == 0.0
        elif row["target"] == "signal_B":
            assert row["excess"] < 0
        else:
            assert row["excess"] > 0
    two = next(r for r in cases if r["n"] == 512 and r["r"] == 32 and r["m"] == 2)
    assert two["shared_theory"] == pytest.approx(0.5398931, abs=1e-7)
    assert two["quadratic_theory"] == pytest.approx(0.557993, abs=1e-6)


def test_equal_family_mass_is_not_equal_profile_weight():
    assert losses(0.02, 1, 0.6, 0) == losses(0.02, 1, 0.6, 0.6)
    assert losses(0.02, 0.5, 0.6, 0)[1] > losses(0.02, 0.5, 0.6, 0.6)[1]


def test_nested_geometry():
    x, y, c = design(512, 32, 2, "weak")
    x2, y2, c2 = design(512, 32, 16, "weak")
    assert (x == x2[:, [0, 1, -1]]).all() and (y == y2).all() and c == c2 == 2
    assert (x[:, 0] != x[:, 1]).sum() == 16
    with pytest.raises(ValueError):
        design(512, 32, 30, "weak")
