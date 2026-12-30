"""Offline checks of the CPU search, replay and journal audit. No estimator is trained."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from research.cpu202 import bench, check, search


@pytest.mark.parametrize("name,thread", [
    ("catboost", "thread_count"), ("lightgbm", "num_threads"), ("xgboost", "nthread"),
])
def test_candidate_stream_keeps_original_six_and_is_index_addressable(name, thread):
    def proposal(slot, available=True):
        return search.proposal(name, 2048, 203011, slot, available)

    for i, original in enumerate(search.bench.configs(name, 2048, 203011)):
        expected = dict(original)
        if name == "catboost":
            expected["leaf_estimation_iterations"] = 10
        assert proposal(i) == proposal(i, False) == (expected, False)
    assert proposal(6) == (proposal(0)[0], True)
    assert proposal(6, False)[1] is False
    indices = [7, 8, 29, 511]
    first = {i: proposal(i) for i in indices}
    assert first == {i: proposal(i) for i in reversed(indices)}
    for i, (params, _) in first.items():
        assert proposal(i, False)[1] is False
        assert params[thread] == 1 and .025 <= params["learning_rate"] <= .2
        if name == "catboost":
            assert params["leaf_estimation_iterations"] == 10
    for invalid in (-1, 512):
        with pytest.raises(ValueError, match="Unknown configuration"):
            proposal(invalid)


@pytest.mark.parametrize("name", check.LIBS)
def test_native_codes_have_fixed_vocabulary_even_for_unseen_and_all_zero(name):
    x = np.array([[1., 5., 0., 0., 0.], [0., 3., 0., 0., 1.],
                  [0., 2., 1., 0., 0.], [0., 4., 0., 1., 0.]])
    encoder = search.Encoding(x[:2], np.array([0, 1, 0, 2, 2]))
    assert encoder.blocks == [[0, 2], [3, 4]] and encoder.cats == [0, 2]
    frame = encoder.frame(x[2:], name)
    np.testing.assert_array_equal(frame.to_numpy(), [[2, 2., 0], [0, 4., 1]])
    for idx in ("0", "2"):
        if name == "catboost":
            assert frame[idx].dtype == np.int32
        else:
            assert list(frame[idx].cat.categories) == [0, 1, 2]
            assert list(frame[idx].cat.categories) == list(encoder.frame(x[:2], name)[idx].cat.categories)
    x[2, 0] = 1.
    with pytest.raises(ValueError, match="Non one-hot"):
        encoder.frame(x[2:], name)
    with pytest.raises(ValueError, match="No native"):
        search.Encoding(x, np.arange(5)).frame(x, name)


def _fake_run(monkeypatch, *, target=26, replay=None, grouped=True, rate=1):
    """The first refit is expensive and is displaced by the mandatory seventh trial."""
    losses = [.8, .7, .6, .5, .4, .3, .1, .9]
    x = np.column_stack((np.arange(12) % 2, np.arange(12), np.zeros(12))).astype(float)
    x[-1, [0, 2]] = (0., 1.)
    y = np.arange(12) % 2
    tr, val = np.arange(8), np.arange(8, 12)
    groups = np.array([0, 1, 0]) if grouped else np.arange(3)
    # Poison the held-out input. Looking at test rows to identify one-hot groups would fail.
    data = x, y, np.full((2, 3), np.nan), None, tr, val, groups
    now, slots, refits = 0, [], []
    actual_encoding = search.Encoding

    def encoding(train, mapping):
        np.testing.assert_array_equal(train, x[tr])
        return actual_encoding(train, mapping)

    def fake_train(name, params, design, labels, rounds, valid, native_cols):
        nonlocal now
        if valid is not None:
            i = len(slots)
            slots.append(i)
            now += rate
            assert len(design) == len(tr) and rounds == 8
            np.testing.assert_array_equal(labels, y[tr])
            np.testing.assert_array_equal(valid[1], y[val])
            if i == 6 and grouped:
                assert native_cols == [0] and valid[0]["0"].iloc[-1] == 2
            return None, [losses[i]]
        i = slots[-1]
        refits.append(i)
        now += rate * (101 if i == 0 else 3)
        assert len(design) == len(x) and rounds == 1
        np.testing.assert_array_equal(labels, y)

        def predict(z, prediction_type, thread_count):
            assert prediction_type == "RawFormulaVal" and thread_count == 1
            assert z.shape[1] == (2 if native_cols else 3)
            return np.full(len(z), i, dtype=np.float64)

        return SimpleNamespace(predict=predict), None

    with monkeypatch.context() as scoped:
        scoped.setattr(search, "time", SimpleNamespace(process_time_ns=lambda: now))
        scoped.setattr(search, "Encoding", encoding)
        scoped.setattr(search, "train", fake_train)
        fixed, tuned, log, clock = search.search("catboost", 203011, data, 8, target, replay)
    for model, info in (fixed, tuned):
        expected = np.dot(info["weights"], info["indices"])
        np.testing.assert_allclose(model.decision_function(x), expected)
        assert info["stages"] == ["search"]*6 + ["refit"]*6
    assert refits == list(range(min(len(slots), 7)))
    return dict(task="toy", seed=203011, search={"catboost": log},
                records={"fixed_catboost": fixed[1], "tuned_catboost": tuned[1]},
                cpu=dict(target_ns=target, ledger={"catboost": clock},
                         rows={"fixed_catboost": {"cpu": clock["fixed_ns"]/1e9},
                               "tuned_catboost": {"cpu": clock["full_ns"]/1e9}}))


def _ledger(r):
    return check.ledger(r, "catboost", 8, {"features": 3})


def test_first_crossing_displacement_ties_and_replay(monkeypatch):
    r = _fake_run(monkeypatch)
    c = r["cpu"]["ledger"]["catboost"]
    assert c["fixed_ns"] == 122 and c["full_ns"] == 127
    assert r["records"]["fixed_catboost"]["indices"] == list(range(6))
    # Eight searches plus six surviving refits. The displaced 101 ns is real but not charged.
    assert r["records"]["tuned_catboost"]["indices"] == list(range(1, 7))
    assert c["cost_ns"] == 26 and c["clock"][-1]["refit_ns"] == 0
    assert search.best_six([{"loss": .4}]*7) == list(range(6))
    assert _ledger(r)["met"] and _ledger(r)["novel"] == 1
    assert len(_fake_run(monkeypatch, target=1)["search"]["catboost"]["trials"]) == 7
    assert len(_fake_run(monkeypatch, target=1, grouped=False)["search"]["catboost"]["trials"]) == 6
    repeated = _fake_run(monkeypatch, target=1, replay=8, rate=100)
    assert repeated["cpu"] != r["cpu"]
    assert repeated["search"] == r["search"] and repeated["records"] == r["records"]


@pytest.mark.parametrize("target,replay", [(0, None), (1, 6), (1, 513)])
def test_invalid_policy_rejected_before_first_trial(monkeypatch, target, replay):
    with pytest.raises(ValueError, match="Invalid policy"):
        _fake_run(monkeypatch, target=target, replay=replay)


@pytest.mark.parametrize("path,value,message", [
    (("cpu", "target_ns"), 25, "continued after budget"),
    (("cpu", "target_ns"), 27, "total CPU"),
    (("cpu", "ledger", "catboost", "full_ns"), 126, "total CPU"),
    (("cpu", "ledger", "catboost", "cost_ns"), 127, "total CPU"),
    (("cpu", "ledger", "catboost", "fixed_ns"), 121, "fixed CPU"),
    (("cpu", "ledger", "catboost", "clock", 7, "refit_ns"), 1, "unchosen fit"),
    (("cpu", "ledger", "catboost", "clock", 7, "search_ns"), -1, "invalid candidate"),
    (("search", "catboost", "blocks"), [[0, 2], [1, 2]], "bad logical field"),
    (("search", "catboost", "trials", 6, "native"), False, "indicators"),
    (("search", "catboost", "trials", 7, "evaluated"), 9, "invalid candidate"),
    (("search", "catboost", "trials", 7, "params", "thread_count"), 2, "threads"),
    (("search", "catboost", "trials", 7, "params", "leaf_estimation_iterations"), 1, "CatBoost settings"),
    (("records", "tuned_catboost", "indices"), list(range(6)), "final subset"),
    (("records", "fixed_catboost", "path_losses", 0), .1, "final subset"),
])
def test_ledger_rejects_tampered_measurements(monkeypatch, path, value, message):
    r = _fake_run(monkeypatch)
    record = r
    for key in path[:-1]:
        record = record[key]
    record[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        _ledger(r)


def test_underfunding_is_reported_only_at_hard_limit(monkeypatch):
    r = _fake_run(monkeypatch)
    entry = r["search"]["catboost"]
    costs = r["cpu"]["ledger"]["catboost"]
    for _ in range(512-len(entry["trials"])):
        entry["trials"].append(deepcopy(entry["trials"][-1]))
        costs["clock"].append(dict(search_ns=0, refit_ns=0))
    r["cpu"]["target_ns"] = 27
    assert _ledger(r)["met"] is False
    costs["clock"].pop()
    with pytest.raises(ValueError, match="trials"):
        _ledger(r)


def test_native_audit_verifies_the_proposal_stream_and_stages():
    # The archived pilot supplies real hashes and attributions. Never invoke training.
    cfg = check._protocol(202)
    record = check.archive(202, 8)[0]
    t, s = record["task"], record["seed"]
    meta = {**cfg["data"][t], **cfg["train"][t][str(s)]}
    bench.audit(record, cfg["cap"], meta, True)
    changed = deepcopy(record)
    changed["search"]["lightgbm"]["trials"][-1]["params"]["learning_rate"] = 1.
    with pytest.raises(ValueError, match="search settings"):
        bench.audit(changed, cfg["cap"], meta, True)
    cat = record["records"]["tuned_catboost"]
    check.validate(cat, (t, s, "catboost"))
    cat["stages"][5] = "refit"
    with pytest.raises(ValueError, match="CatBoost calls"):
        check.validate(cat, (t, s, "catboost"))
