"""047 design invariants on fake draws and model stubs, without running panel histories."""
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lightgbm")
from boostpaths import early_small as sm


@pytest.fixture
def draws(monkeypatch):
    calls = []

    def fake_draw(world, size, seed):
        calls.append((world, size, seed))
        i = np.arange(size)
        X = np.column_stack((np.sin(i), np.full(size, seed, dtype=float)))
        return sm.c.Cohort(X, (i % 3 == 0).astype(np.int8), np.full(size, .25))

    monkeypatch.setattr(sm.c, "draw", fake_draw)
    return calls


def test_keys_and_seeds():
    keys = sm.keys()
    assert keys == list(product(("consumer", "business", "proxy"), range(32),
                                ("budget", "train"), (1000, 3000, 5000, 10000)))
    assert len({sm.seed_for(k) for k in keys}) == 96
    for w, rep, mode, n in keys:
        assert sm.seed_for((w, rep, mode, n)) == 147000000 + 100000 * sm.ec.WORLDS.index(w) + 100 * rep


def test_prefixes_include_the_same_label_uniforms(draws):
    past = {(mode, n): sm.past(("business", 5, mode, n))
            for mode, n in product(sm.MODES, sm.SIZES)}
    assert draws == [("business", size, 147100500 + j)
                     for j, size in enumerate((10000, 800, 1500, 1500, 1500), 1)] * 8
    for (mode, n), blocks in past.items():
        expected = ((n // 2, n // 20, 3 * n // 20, 3 * n // 20, 3 * n // 20)
                    if mode == "budget" else (n, 800, 1200, 1200, 1200))
        assert tuple(blocks) == sm.ec.PAST
        assert tuple(len(b.y) for b in blocks.values()) == expected
        for role, block in blocks.items():
            longest = past["train" if role in ("train", "within") else "budget", 10000][role]
            for field in ("X", "y", "p"):
                np.testing.assert_array_equal(getattr(block, field), getattr(longest, field)[:len(block.y)])


def test_tail_normalization_and_compensation():
    v = np.array([[10., 1., 1., -1.], [1., 5., -4., 1.], [7., 2., 2., 2.]])
    out = sm._complexity(v)
    tail = v[:, 1:]
    C = np.sum(np.diff(tail, axis=1)**2, axis=1)
    Cpi = 2 * np.sum((tail - tail.mean(axis=1, keepdims=True))**2, axis=1)
    expected = np.divide(C, Cpi, out=np.ones_like(C), where=Cpi > 1e-12) - 1
    assert out["C"] == pytest.approx(C.mean())
    assert out["Cpi"] == pytest.approx(Cpi.mean())
    assert out["A"] == pytest.approx((np.abs(tail).sum(axis=1) - np.abs(tail.sum(axis=1))).mean())
    assert out["C_relative"] == pytest.approx(C.mean() / Cpi.mean() - 1)
    assert out["C_local"] == pytest.approx(expected.mean())
    assert out["C_local"] != pytest.approx(out["C_relative"])
    for n in (1, 2):
        assert all(value == 0 for value in sm._complexity(v[:, :n]).values())


def test_blind_view_and_assessment_only_audit(monkeypatch, draws):
    key = ("consumer", 0, "budget", 1000)
    seed = sm.seed_for(key)
    x = np.arange(60, dtype=float)
    reference = np.column_stack((np.sin(x), x))
    data = {"test": reference, "h0": reference + .1,
            "far": reference + .4, "joint": reference + .4}

    def fit(blocks, initial):
        assert initial == seed and tuple(blocks) == ("train", "tune", "cal")
        assert all(b.p is None for b in blocks.values())

        def candidate(profile, slope):
            return SimpleNamespace(model=profile, val=.1, start=0, trees=3,
                                   fingerprint=lambda: profile,
                                   z=lambda X: slope * X[:, 0] - 1.)
        return {"free": [candidate("free", .8)], "conservative": [candidate("conservative", .3)]}

    def forecast(fits, validation, new, seeds):
        assert seeds == (seed + 40, seed + 41)
        assert [f[0].model for f in fits] == ["free", "conservative"]
        assert len(validation.y) == 150 and validation.p is None
        for X, period in zip(new, ("test", "h0", "far", "joint"), strict=True):
            assert isinstance(X, np.ndarray) and X is data[period]
        return [{"order": float(v.mean())} for v in new[1:]]

    def features(initial, *, blind):
        assert initial == seed and blind
        return data

    def forbidden(*args, **kwargs):
        pytest.fail("Outcome generation before reveal")

    monkeypatch.setattr(sm.ec, "fit", fit)
    monkeypatch.setattr(sm.ec, "new_x", features)
    monkeypatch.setattr(sm.diag, "forecast", forecast)
    monkeypatch.setattr(sm.ec, "futures", forbidden)
    forecasts, = sm.predict(key)
    assert len(draws) == 5 and all(call[2] != seed + 8 for call in draws)
    assert [r["horizon"] for r in forecasts] == ["h0", "far", "joint"]
    assert all(r["train_n"] == 500 and r["diagnostic_n"] == 150 for r in forecasts)
    assert forecasts[1]["order"] == forecasts[2]["order"]

    def future(world, initial, *, blind):
        assert world == key[0] and initial == seed and blind
        return {r: sm.c.Cohort(X, (x % 3 == 0).astype(np.int8),
                               np.full(len(X), .5 if r == "joint" else .25))
                for r, X in data.items()}

    evaluate = sm.ec.evaluate

    def check_roles(z, blocks):
        assert tuple(blocks) == ("train", "within", "validation", "test", "h0", "far", "joint")
        return evaluate(z, blocks)

    monkeypatch.setattr(sm.ec, "futures", future)
    monkeypatch.setattr(sm.ec, "evaluate", check_roles)
    monkeypatch.setattr(sm.c, "trace", lambda m, X, t: (np.ones((len(X), t)), t))
    metrics, gaps, targets = sm.reveal(key)
    assert len(draws) == 11 and draws[-1] == (key[0], 2400, seed + 8)
    assert len(metrics) == 16 and len(gaps) == 6 and len(targets) == 3
    assert {r["horizon"] for r in gaps + targets} == {"h0", "far", "joint"}
    assert [r["rows"] for r in metrics if r["period"] == "audit"] == [2400, 2400]
    assert targets[1]["target_x"] == targets[2]["target_x"]
    assert targets[1]["expected"] != targets[2]["expected"]
    assert targets[1]["observed"] == targets[2]["observed"]
    for pred, target in zip(forecasts, targets, strict=True):
        assert all(pred[k] == target[k] for k in ("world", "rep", "mode", "n", "horizon",
                                                  "free", "conservative"))


def test_single_class_within_preserves_loss_and_undefined_rank():
    blocks, values = {}, {}
    for role in ("train", "within", "validation", "test", *sm.HORIZONS):
        y = np.array([0, 1, 0, 1]) if role != "within" else np.zeros(4)
        blocks[role] = sm.c.Cohort(np.ones((4, 1)), y, np.full(4, .25))
        values[role] = np.full(4, -1.)
    scores, gaps = sm._evaluate(values, blocks)
    within = scores["within"]
    assert all(np.isnan(within[f]) for f in ("auc", "gini", "slope"))
    assert within["loss"] == pytest.approx(np.log1p(np.exp(-1.)))
    assert within["risk"] == pytest.approx(within["loss"] + .25)
    for row in gaps.values():
        assert np.isnan(row["auc_same_time"])
        assert row["same_time"] == pytest.approx(-.5)
        assert row["absolute"] == row["harm"] == 0
