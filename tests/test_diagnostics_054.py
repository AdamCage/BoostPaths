"""Offline tests of the independent 054 diagnostics."""
from pathlib import Path
import runpy

import numpy as np
import pytest


_AUDIT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "research/diagnostics_054.py"))


def test_scenario_groups_ignore_property_queries_and_board_orientation():
    group_ids = _AUDIT["group_ids"]
    assignments = group_ids("auction", np.array([[1, 2, 0, 3, 5], [1, 2, 0, 3, 7], [1, 1, 0, 3, 5]]))
    assert assignments[0] == assignments[1] != assignments[2]
    board = np.array([[1, 1, 0], [1, 0, 2], [0, 0, 2]])
    states = [np.rot90(t, k) for t in (board, np.fliplr(board)) for k in range(4)]
    states.append(np.zeros_like(board))
    onehot = np.eye(3)[np.stack(states)].reshape(len(states), -1)
    ids = group_ids("tictactoe", onehot)
    assert len(set(ids[:-1])) == 1 and ids[-1] != ids[0]
    with pytest.raises(ValueError, match="indicators"):
        group_ids("tictactoe", onehot*0)


def test_ties_caps_and_reuse_in_independent_portfolio_choice():
    choose = _AUDIT["expected_choice"]
    rows = {}
    for m in ("extra", "cat_random", "xgb"):
        rows[0 if m == "xgb" else 3, m] = dict(
            method=m, draw=0 if m == "xgb" else 3, tree_count=9,
            cv=[.4, .3, .3, .3, .3, .4, .5, .6, .7], logloss=[.1]*9, brier=[.1]*9,
            auc=[.5]*9, constant=[0]*9)
    rows[3, "extra"]["logloss"][1] = 42.  # External score must not affect selection.
    rows[0, "xgb"]["cv"][6] = .2
    small = choose(rows, "portfolio", 3, 160)
    large = choose(rows, "portfolio", 3, 640)
    assert (small["fitted"], small["param"], small["actual"], small["logloss"]) == ("extra", 10, 9, 42.)
    assert (large["fitted"], large["param"], large["reused"]) == ("xgb", 320, 1)


def test_internal_seed_reuse_only_crosses_tasks_and_stages():
    counts = _AUDIT["streams"]()
    assert counts["root_ids_per_random_method"] == 2880
    assert counts["minimum_gap"] == 8192
    assert counts["internal"]["feature"]["unique"] == 1883
    for profile in counts["internal"].values():
        assert profile["collisions_within_task"] == profile["collisions_within_stage"] == 0
