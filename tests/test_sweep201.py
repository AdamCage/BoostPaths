"""Independent dense checks for the fixed-grid parity experiment."""
import csv
from itertools import combinations
import sys

import numpy as np
import pytest

from research.seal201 import sweep as sim


def _direct(y, signs):
    """Twice the improvement from a two-parameter penalized Newton solve."""
    a = np.column_stack((np.ones(len(y)), signs))
    b = a.T @ (y - .5) / len(y)
    h = .25 * (a.T @ a) / len(y) + np.diag([0., .01])
    return b @ np.linalg.solve(h, b) - b[0]**2 / .25


def _parity(cells, subset, cuts):
    signs = np.ones(cells.shape[1])
    for j, k in zip(subset, cuts, strict=True):
        signs[cells[j] < k] *= -1.
    return signs


def test_all_median_scores_match_dense_newton_solves():
    cells, y, _ = sim.sample(512, (2, 6, 2, 6), np.random.default_rng(42))
    candidates = list(combinations(range(8), 4))
    np.testing.assert_array_equal(sim.SUPPORTS, candidates)
    direct = [_direct(y, _parity(cells, s, [4]*4)) for s in candidates]
    np.testing.assert_allclose(sim.screening_scores(cells, y), direct, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("target", sim.CASES.values())
def test_cut_histograms_and_both_sweeps_match_full_search(target):
    cells, y, support = sim.sample(2048, target, np.random.default_rng(16))
    got = sim.sweeps(cells, y, support, np.random.default_rng(512))
    cuts = [4]*4
    current = _direct(y, _parity(cells, support, cuts))
    for step in range(2):
        for j in range(4):
            scores = []
            for k in range(1, 8):
                trial = cuts.copy()
                trial[j] = k
                scores.append(_direct(y, _parity(cells, support, trial)))
            other = _parity(cells, np.delete(support, j), np.delete(cuts, j))
            fast = sim._cut_scores(cells[support[j]], other, y, y.sum())
            np.testing.assert_allclose(fast, scores, atol=1e-15, rtol=1e-12)
            assert scores.count(max(scores)) == 1
            assert max(scores) >= current - 1e-15
            cuts[j] = scores.index(max(scores)) + 1
            current = max(scores)
        np.testing.assert_array_equal(got[step], cuts)


def test_ties_keep_current_cut_and_do_not_force_first_support():
    rng = np.random.default_rng(331)
    scores = np.zeros(70)
    winners = {sim._winner(scores, rng) for _ in range(1000)}
    assert winners == set(range(70))
    assert sim._winner(np.array([1., 0., 1.]), rng, current=2) == 2
    cells, _, true = sim.sample(512, sim.CASES["eighth"], rng)
    y = np.ones(512)
    np.testing.assert_array_equal(sim.screening_scores(cells, y), np.zeros(70))
    np.testing.assert_array_equal(sim.sweeps(cells, y, true, rng), np.full((2, 4), 4))


def test_generation_uses_random_support_and_bernoulli_noise():
    expected = (1, 7, 1, 7)
    rng = np.random.default_rng(93)
    cells, y, actual = sim.sample(512, expected, np.random.default_rng(93))
    subset = list(combinations(range(8), 4))[rng.integers(70)]
    x = rng.random((8, 512))
    signs = np.prod(np.where(x[list(subset)] >= np.array(expected)[:, None]/8, 1, -1), axis=0)
    np.testing.assert_array_equal(actual, subset)
    np.testing.assert_array_equal(cells, np.floor(x * 8))
    np.testing.assert_array_equal(y, rng.random(512) < .5 + .3*signs)


def test_screened_search_receives_no_truth_and_runs_even_on_miss(monkeypatch):
    # A failed screen must not bypass or alter either optimization.
    selected, true = sim.SUPPORTS[0], sim.SUPPORTS[-1]
    cells = np.zeros((8, 512), dtype=np.int8)
    y = np.zeros(512)
    seen = []
    monkeypatch.setattr(sim, "sample", lambda n, q, rng: (cells, y, true))
    monkeypatch.setattr(sim, "screening_scores", lambda x, y: -np.arange(70))

    def observe(x, labels, support, rng):
        assert x is cells and labels is y
        seen.append(tuple(support))
        return np.full((2, 4), 4)

    monkeypatch.setattr(sim, "sweeps", observe)
    np.testing.assert_array_equal(sim.trial("median", 512, 0), [False, False, False, True, True])
    assert seen == [tuple(selected), tuple(true)]


def test_paired_coverage_and_reproducibility():
    assert sim.OUTPUT.read_bytes() == sim.render()
    with sim.OUTPUT.open(encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9
    assert {(r["case"], int(r["n"])) for r in rows} == {
        (k, n) for k in ("median", "quarter", "eighth") for n in (512, 2048, 8192)}
    for row in rows:
        assert int(row["reps"]) == 128
        counts = {k[:-6]: int(v) for k, v in row.items() if k.endswith("_count")}
        for name, count in counts.items():
            assert 0 <= count <= 128 and float(row[name+"_rate"]) == count/128
        for step in ("one", "two"):
            assert counts["selected_"+step] <= min(counts["support"], counts["supplied_"+step])


def test_default_checks_only_and_build_cannot_replace(tmp_path, monkeypatch):
    path = tmp_path / "sweep.csv"
    monkeypatch.setattr(sim, "OUTPUT", path)
    monkeypatch.setattr(sim, "render", lambda: b"expected")
    path.write_bytes(b"old")
    monkeypatch.setattr(sys, "argv", ["sweep.py"])
    with pytest.raises(ValueError):
        sim.main()
    monkeypatch.setattr(sys, "argv", ["sweep.py", "--build"])
    with pytest.raises(FileExistsError):
        sim.main()
    assert path.read_bytes() == b"old"
