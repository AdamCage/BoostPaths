"""Local policy comparisons using the numerical examples in 051 and the stop test."""
from dataclasses import asdict, replace
import gzip
import json
import os
import sys

import numpy as np
import pytest

from boostpaths.trace_capture import Config, has_trace
from boostpaths.trace_decisions import POLICIES, audit_case, replay_case


@pytest.fixture(scope="module", autouse=True)
def native():
    try:
        ready = has_trace()
    except ImportError:
        ready = False
    if not ready:
        if os.environ.get("BOOSTPATHS_REQUIRE_TRACE") == "1":
            pytest.fail("Missing trace ABI 1")
        pytest.skip("Missing trace ABI 1")


@pytest.fixture(scope="module")
def history():
    from boostpaths.penalty_oracle import _fixture
    X, y = _fixture(35)
    cfg = Config(rounds=3, leaves=4, depth=-1, bins=255, min_data=1, min_hess=.001, seed=0)
    return X, y, audit_case(X, y, cfg)


def test_comparison_at_actual_state(history):
    _, _, (obs, edges, decisions) = history
    assert len(edges) == len({(e["tree"], e["node"], e["feature"], e["bin_id"]) for e in edges})
    assert len(decisions) == 3 * 3 * 4
    assert tuple(r["policy"] for r in decisions[:4]) == POLICIES
    assert all(r["change"] == "same" for r in decisions if not r["active"])
    assert all(r["repeat_root"] is None for r in decisions if r["tree"] == 1 or r["state"] != 0)
    assert all(r["raw_gap"] >= 0 for r in decisions)
    assert all(r["actual_leaves"] == 4 and r["accepted"] == 1 for r in decisions)
    by_state = {(r["state"], r["policy"]): r for r in decisions if r["tree"] == 3}
    root = by_state[0, "history"]
    assert root["change"] == root["within"] == "threshold"
    assert (root["base_repeat_root"], root["repeat_root"]) == (0, 1)
    assert root["base_threshold"] == pytest.approx(3.5)
    assert root["threshold"] == pytest.approx(4.5)
    assert root["raw_gap"] == pytest.approx(root["base_raw"] - root["raw"])
    assert by_state[1, "zero"]["within"] == "feature"
    assert by_state[2, "history"]["change"] == "leaf"
    assert by_state[2, "history"]["within"] == "same"
    assert by_state[2, "standard"]["node"] == "rootLR"
    assert by_state[2, "history"]["node"] == "rootLL"
    for edge in edges:
        if edge["raw"] is None:
            assert edge["net_history"] is None and edge["actual_cost"] is None
        else:
            assert edge["cost_history"] == edge["actual_cost"]
            assert edge["net_history"] == edge["actual_net"]
            assert edge["net_zero"] == pytest.approx(edge["raw"] - edge["cost_zero"])
            assert edge["cost_shuffle"] == pytest.approx(.5 / obs.config.eta * max(0., edge["delta_shuffle"]))


def test_unpenalized_fit_retains_counterfactuals(history):
    X, y, (obs, _, _) = history
    _, edges, decisions = audit_case(X, y, replace(obs.config, penalty=0.))
    assert all(e["actual_cost"] in (None, 0.) for e in edges)
    assert any((e["cost_history"] or 0.) > 0. for e in edges)
    root = next(r for r in decisions if r["tree"] == 3 and r["state"] == 0 and r["policy"] == "history")
    assert root["change"] == "threshold"
    # After the first split the ordinary baseline must use this fit's nodes.
    final = next(r for r in decisions if r["tree"] == 3 and r["state"] == 2 and r["policy"] == "standard")
    assert final["node"] == "rootLL"


def test_unaccepted_attempt_and_no_ranking():
    X = np.repeat([0., 1.], 250)[:, None]
    y = np.zeros(500, dtype=int)
    y[:3] = y[-7:] = 1
    _, _, decisions = audit_case(X, y, Config(history="zero", l2=0., min_data=1))
    attempts = [r for r in decisions if not r["accepted"]]
    assert len(attempts) == 4 and all(r["actual_leaves"] == 1 for r in attempts)
    zero = next(r for r in attempts if r["policy"] == "zero")
    assert (zero["change"], zero["within"], zero["base_stop"], zero["stop"]) == ("stop", "stop", 0, 1)
    assert zero["raw_gap"] is None and zero["repeat_root"] is None and zero["base_repeat_root"] == 1
    both = next(r for r in decisions if r["base_stop"])
    assert both["change"] == "both_stop" and both["within"] == "unavailable"


def test_replay_without_abi(history, monkeypatch):
    X, y, (obs, edges, decisions) = history
    cfg = Config(**json.loads(json.dumps(asdict(obs.config))))
    trees = json.loads(json.dumps(obs.trees))
    events = gzip.decompress(gzip.compress(obs.events))
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    assert replay_case(X, y, cfg, events, trees) == (edges, decisions)
    _, off = replay_case(X, y, cfg, events, trees, penalty=0.)
    assert all(r["change"] == "same" for r in off)
    with pytest.raises(ValueError):
        replay_case(X, y, cfg, events, trees, penalty=-1.)
