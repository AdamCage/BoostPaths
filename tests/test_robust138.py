"""Combinatorial and archive checks for the post-hoc 131 sensitivity analysis."""
from itertools import product
import sys

import numpy as np
import pytest
from scipy.stats import wilcoxon

from research.robust138 import run


@pytest.mark.parametrize("weights", [
    [0, 0, 0], [1, 1, 4], [1, -3, 5, 0], [-4, 4, 0, 2, -2],
    [2**72, 1, -(2**71), 0, 0], [2**63-2, 1],
])
def test_exact_tail_matches_direct_enumeration(weights):
    observed = abs(sum(weights))
    count = sum(abs(sum(s*v for s, v in zip(signs, weights))) >= observed
                for signs in product((-1, 1), repeat=len(weights)))
    assert run.exact_count(weights) == count
    assert run.exact_count([-w for w in weights]) == count


def test_zero_midrank_and_integer_scaling():
    assert run.signed_ranks([3, -2, 0, 2, -1, 0]) == [8, -5, 0, 5, -2, 0]
    assert run.signed_ranks([0, 0]) == [0, 0]
    assert run.signed_ranks([2**72+1, 2**72]) == [4, 2]
    # Keep a tiny nonzero total even if an intermediate float sum loses it.
    a = np.array([[1., 2.**-80, 0.], [1., 0., 0.]])
    b = np.array([[0., 0., 1.], [0., 0., 0.]])
    assert run.integer_weights(a, b) == [1, 2**80]
    with pytest.raises(ValueError):
        run.integer_weights(a, b[:1])


def test_bonferroni_and_duplicate_sign_assignments():
    a = np.array([[0.], [1.], [1.], [2.]])
    b = np.zeros_like(a)
    stats = run.sign_tests(a, b, True)
    assert stats["w_plus"] == 6 and stats["w_minus"] == 0
    assert stats["assignments"] == 16 and stats["zeros"] == 1
    for k in ("mean", "signed_rank"):
        assert stats[k+"_count"] == 4
        assert stats[k+"_bonf3"] == .75
        assert run.sign_tests(a, a, True)[k+"_bonf3"] == 1
        assert run.sign_tests(a, a, False)[k+"_bonf3"] is None


def test_drop_pairs_keep_the_other_tasks():
    rows = run.drop_pairs(list("abcd"), np.array([3., 1., 2., 4.]), .95)
    assert len(rows) == 6
    assert rows[0]["omit_1"] == "a" and rows[0]["omit_2"] == "b"
    np.testing.assert_allclose([r["delta"] for r in rows], [3, 2.5, 1.5, 3.5, 2.5, 2])


def test_paired_seed_choices_match_brute_force():
    values = np.array([[-2., -.5, -1.], [2., 1., 1.5], [2., -3., 1.]])
    rows, stats = run.stress(list("abc"), values)
    brute = [np.mean(v) for v in product(*values)]
    assert stats["choices"] == len(brute)
    assert stats["stress_low"] == min(brute) and stats["stress_high"] == max(brute)
    assert stats["both_signs"] == stats["always_win"] == stats["always_lose"] == 1
    assert rows[0]["high_seed"] == run.SEEDS[1]


def test_changed_manifest_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "SOURCE", tmp_path)
    (tmp_path / "checksums.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="manifest"):
        run.read_log()


def test_exact_distribution_on_the_archived_panel():
    result = run.tables()
    assert {k: len(v) for k, v in result.items()} == {
        "summary": 5, "tasks": 100, "drop_two": 950, "seeds": 15,
    }
    for summary in result["summary"]:
        delta = [v["delta"] for v in result["tasks"] if v["reference"] == summary["reference"]]
        assert len(set(map(abs, delta))) == 20 and 0 not in delta
        assert summary["signed_rank_p"] == wilcoxon(delta, method="exact").pvalue
        assert summary["mean_count"] % 2 == 0
        assert summary["pair_low"] <= summary["delta"] <= summary["pair_high"]
        assert summary["stress_low"] <= summary["delta"] <= summary["stress_high"]


def test_check_refuses_modified_output(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "DEST", tmp_path)
    monkeypatch.setattr(run, "render", lambda: {"summary.csv": b"data"})
    monkeypatch.setattr(sys, "argv", ["run", "--build"])
    run.main()
    monkeypatch.setattr(sys, "argv", ["run", "--check"])
    run.main()
    (tmp_path / "summary.csv").write_bytes(b"other")
    with pytest.raises(ValueError, match="138 file mismatch"):
        run.main()
