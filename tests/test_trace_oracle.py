"""Numerical fixtures only. Set BOOSTPATHS_REQUIRE_TRACE=1 in the 055 check."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from boostpaths.trace_oracle import Config, capture, choose, has_trace, verify


@pytest.fixture(scope="module")
def native():
    try:
        ready = has_trace()
    except ImportError:
        ready = False
    if not ready:
        message = "Build native/trace_build.py, set PYTHONPATH=outputs/trace-lgb"
        if os.environ.get("BOOSTPATHS_REQUIRE_TRACE") == "1":
            pytest.fail(message)
        pytest.skip(message)


def fixture():
    rng = np.random.default_rng(5151)
    X = rng.normal(size=(192, 5))
    X[:, 2] = 0.  # constant column changes internal feature numbering
    X[:, 3] = X[:, 1] < 0
    y = (np.arange(192) < 7).astype(int)
    return X, y


@pytest.mark.parametrize("kw", [dict(eta=0), dict(history="bad"), dict(l2=-1),
                                dict(min_hess=0), dict(seed=-1), dict(min_data=0)])
def test_invalid_profile(kw):
    with pytest.raises(ValueError):
        Config(**kw).params()


def test_native_fixture_051(native):
    from boostpaths import penalty_oracle as old
    for seed in old.SEEDS:
        X, y = old._fixture(seed)
        cfg = Config(rounds=3, leaves=4, depth=-1, bins=255, min_data=1,
                     min_hess=.001, seed=0)
        common = old._state(old._fit(X, y, "standard"), X, y)
        for mode, kw in [("standard", dict(penalty=0.)), ("history", {}),
                         ("zero", dict(history="zero"))]:
            obs = capture(X, y, replace(cfg, **kw))
            audit = verify(X, y, obs)
            rounds, _ = old._solutions(X, common, mode)
            for state, expected in zip(audit.states[-3:], rounds, strict=True):
                winning = state.winner
                assert (winning.node, winning.feature) == (expected[0].node, expected[0].feature)
                assert winning.threshold == pytest.approx(expected[0].threshold)
                assert winning.net == pytest.approx(expected[0].score, abs=1e-10)


@pytest.mark.parametrize("history", ["previous", "zero", "shuffle"])
def test_every_visited_edge_and_cached_priority(native, history):
    X, y = fixture()
    cfg = Config(history=history, min_gain=.1, min_hess=1., min_bin=3)
    obs = capture(X, y, cfg)
    audit = verify(X, y, obs)
    candidates = [c for pool in audit.candidates.values() for c in pool]
    assert {"right_count", "left_hess", "right_hess", "after_break", "parent",
            "pass", "raw_gain"} <= {c.status for c in candidates}
    assert all(c.feature != 2 for c in candidates)
    assert any(c.estimated_right != c.n_right for c in candidates)
    assert any(v is not None and v.state < s.index for s in audit.states for v in s.queue)
    for s in audit.states:
        assert choose(audit.pool(s), cfg) == s.winner
        if s.tree < 3:
            assert choose(audit.pool(s), replace(cfg, penalty=0.)) == s.winner
    assert obs.events == capture(X, y, cfg).events


def test_rare_stop_on_first_penalized_tree(native):
    X = np.repeat([0., 1.], 250)[:, None]
    y = np.zeros(500, dtype=int)
    y[:3] = y[-7:] = 1
    cfg = Config(history="zero", l2=0., min_data=1)
    obs = capture(X, y, cfg)
    audit = verify(X, y, obs)
    assert len(obs.trees) == 2 and audit.attempted_leaves == [2, 2, 1]
    s = audit.states[-1]
    assert s.winner is None
    ordinary = choose(audit.pool(s), replace(cfg, penalty=0.))
    assert ordinary.raw > 0 and ordinary.net < 0 and ordinary.status == "penalty"


def test_ties_and_depth(native):
    x = np.repeat([-1., 0., 1.], 32)
    X = np.column_stack((x, x))
    y = np.zeros(96, dtype=int)
    y[:8] = y[32:56] = y[64:72] = 1
    cfg = Config(rounds=1, leaves=4, depth=1)
    audit = verify(X, y, capture(X, y, cfg))
    assert (audit.states[0].winner.feature, audit.states[0].winner.bin_id) == (0, 1)
    assert {c.status for c in audit.pool(audit.states[1])} == {"depth"}


def test_root_size_filter(native):
    X, y = fixture()
    audit = verify(X, y, capture(X, y, Config(min_data=100)))
    assert audit.attempted_leaves == [1]
    assert {c.status for c in audit.pool(audit.states[0])} == {"size"}


@pytest.fixture(scope="module")
def shuffle(native):
    X, y = fixture()
    return capture(X, y, Config(rounds=3, history="shuffle"))


@pytest.mark.parametrize("field", ["loser", "remove", "filter", "queue", "winner", "shuffle",
                                   "history", "bin", "tail"])
def test_corruptions_fail_even_with_unchanged_dump(shuffle, field):
    X, y = fixture()
    rows = [r.split(",") for r in shuffle.events.decode().splitlines()]
    # A non-winning candidate at tree 1, root. Alter or remove it.
    winner = next(r for r in rows if r[0] == "Q")
    feature = None
    for i, row in enumerate(rows):
        if row[0] == "F":
            feature = row[2]
        if row[0] == "C" and row[4] == "pass" and [feature, row[1]] != winner[2:4]:
            break
    if field == "loser":
        rows[i][-1] = "-1"
    elif field == "remove":
        rows.pop(i)
    elif field == "filter":
        rows[i][4] = "raw_gain"
    elif field == "queue":
        winner[-1] = "0"
    elif field == "winner":
        next(r for r in rows if r[0] == "W")[1] = "-1"
    elif field in ("history", "shuffle"):
        row = next(r for r in reversed(rows) if r[0] == "R")
        row[4 if field == "history" else 5] = "-100"
    elif field == "bin":
        next(r for r in rows if r[0] == "I")[-1] = "100"
    else:
        rows.pop()
    events = ("\n".join(",".join(r) for r in rows) + "\n").encode()
    with pytest.raises(AssertionError):
        verify(X, y, replace(shuffle, events=events))


def test_same_dump_as_separate_051_binary(native):
    root = Path(__file__).resolve().parents[1]
    original = root / "outputs/lgb-path"
    if not (original / "lightgbm/lib").is_dir():
        if os.environ.get("BOOSTPATHS_REQUIRE_TRACE") == "1":
            pytest.fail("Missing separate 051 build")
        pytest.skip("Missing separate 051 build")
    code = """
import json
from pathlib import Path
import lightgbm as lgb
from boostpaths.penalty_oracle import _fixture, has_patch
from boostpaths.trace_capture import Config, has_trace
assert has_patch() and not has_trace()
assert Path(lgb.__file__).resolve().is_relative_to(Path("outputs/lgb-path").resolve())
X, y = _fixture(35)
def fit(cfg):
    p = cfg.params()
    # Keep full-precision internal weights. Default lgb.train reloads text first.
    model = lgb.train(p, lgb.Dataset(X, y), num_boost_round=cfg.rounds, keep_training_booster=True)
    return model.dump_model()["tree_info"]
print(json.dumps([fit(Config(**kw)) for kw in json.loads(input())]))
"""
    profiles = [dict(penalty=0.), {}, dict(history="zero"), dict(history="shuffle")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (original, root / "src"))))
    baseline = json.loads(subprocess.check_output([sys.executable, "-c", code], cwd=root,
                          env=env, input=json.dumps(profiles), text=True))
    from boostpaths.penalty_oracle import _fixture
    X, y = _fixture(35)
    assert [capture(X, y, Config(**kw)).trees for kw in profiles] == baseline
