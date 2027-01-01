"""Independent finite jump examples and tamper checks for the trace summary."""

from copy import deepcopy
from math import hypot, log, sqrt
from types import SimpleNamespace

import pytest

from research.offset256 import trace


def _case():
    tau = 0.2 * sqrt(2 * log(3))
    # Columns 4 and 5 are category evidence for original field 0.
    groups = [0, 1, 1, 2, 0, 0]
    model = SimpleNamespace(encoder_=SimpleNamespace(groups_=groups), tau_=tau, offset=2)
    roots = [2 * tau] * 3
    raw = score = 0.0
    model.levels_ = []
    for steps in [[(4, 0.2), (1, 3.0)], [(0, 1.1), (5, 0.3), (2, 1.0)]]:
        tree = []
        for col, jump in steps:
            field = groups[col]
            old = roots[field]
            new = hypot(old, jump)
            a = jump * (1 + tau / new)
            gain = 2*a*jump - jump**2 - 2*tau*(new - old)
            tree.append([1, col, 0, a*a, gain, jump/a, old*old, jump*jump])
            roots[field] = new
            raw += a*a
            score += gain
        model.levels_.append(tree + [[0] * 8] * (3 - len(tree)))
    structure = dict(raw=raw, score=score, tau=tau, fields=2, levels=5, digest="a" * 64)
    trial = dict(digest="b" * 64, params=dict(offset=2, strength=0.2, evidence=True))
    return model, structure, trial


def test_original_fields_and_sequential_optimum():
    model, structure, trial = _case()
    row = trace.record(("test", 0, 1), model, structure, trial["digest"])
    trace._check(row, trial, structure, 3)
    assert [part[:2] for part in row["parts"]] == [[0, 3], [1, 2]]
    assert row["score"] == pytest.approx(structure["score"], abs=1e-12)
    assert row["max_error"] < 1e-12
    assert 64/65 < row["min_ratio"] < row["ratio"] < 1
    assert row["ratio"] == pytest.approx(row["score"] / row["joint"])
    combined = trace.summary([row, row])
    assert (combined["paths"], combined["fields"], combined["levels"]) == (2, 4, 10)
    assert combined["score"] == 2 * row["score"]
    assert combined["ratio"] == row["ratio"]


def test_no_active_levels_have_no_ratio():
    model, structure, trial = _case()
    model.levels_ = [[[0] * 8]]
    structure.update(raw=0.0, score=0.0, fields=0, levels=0)
    row = trace.record(("empty", 1, 3), model, structure, trial["digest"])
    trace._check(row, trial, structure, 3)
    assert row["ratio"] is row["min_ratio"] is trace.summary([row])["ratio"] is None


def test_reject_changed_scores_counts_and_digests():
    model, structure, trial = _case()
    row = trace.record(("test", 0, 1), model, structure, trial["digest"])
    for key in ("digest", "validation", "ratio", "min_ratio", "levels", "max_error"):
        with pytest.raises(ValueError):
            trace._check(dict(row, **{key: None}), trial, structure, 3)
    for i in range(5):
        edited = deepcopy(row)
        edited["parts"][0][i] += 1
        with pytest.raises(ValueError):
            trace._check(edited, trial, structure, 3)
    # An equal and opposite corruption preserves the total score.
    model.levels_[0][0][4] += 0.005
    model.levels_[0][1][4] -= 0.005
    with pytest.raises(ValueError, match="Per-field"):
        trace.record(("test", 0, 1), model, structure, trial["digest"])
