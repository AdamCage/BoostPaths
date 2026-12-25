"""Root and leaf-wise queue checks for the native split penalty."""
import numpy as np
import pytest

pytest.importorskip("lightgbm")
from boostpaths import penalty_oracle as oracle


@pytest.mark.parametrize("seed", oracle.SEEDS)
def test_exhaustive_reference_matches_ordinary_lightgbm(seed):
    X, y = oracle._fixture(seed)
    model = oracle._fit(X, y, "standard")
    state = oracle._state(model, X, y)
    results = list(oracle._check(seed, X, state, "standard", model))
    assert len(results) == 3
    assert results[0]["candidates"] == 20
    assert all(r["change"] == "same" for r in results)
    # Every active leaf and every nontrivial numeric threshold compete.
    rounds, _ = oracle._solutions(X, state, "history")
    for step, candidates in enumerate(rounds):
        assert len({c.node for c in candidates}) == step + 1
        assert all(c.score <= c.gain for c in candidates)
    assert {(c.feature, c.threshold) for c in rounds[0]} == {
        (f, t + .5) for f in range(4) for t in range(1, 6)
    }


def test_root_threshold_swap_is_already_predicted_on_stock():
    X, y = oracle._fixture(35)
    state = oracle._state(oracle._fit(X, y, "standard"), X, y)
    winners = [oracle._solutions(X, state, mode)[0][0][0] for mode in oracle.MODES]
    assert [(w.feature, w.threshold) for w in winners] == [(1, 3.5), (1, 4.5), (1, 3.5)]
    np.testing.assert_allclose([w.score for w in winners],
                               [3.466289, 3.442011, 3.033233], atol=1e-6)


@pytest.mark.skipif(not oracle.has_patch(), reason="Requires native BoostPaths ABI 1")
def test_all_native_decisions_and_updates():
    records = oracle.audit()
    assert len(records) == 45
    assert sum(r["candidates"] for r in records) == 1517
    assert max(r["gain_error"] for r in records) < 3e-7
    assert max(r["step_error"] for r in records) < 1e-12
    history = {(r["seed"], r["step"]): r for r in records if r["mode"] == "history"}
    assert history[4, 1]["change"] == "feature"
    assert history[7, 3]["change"] == "leaf"
    assert history[9, 2]["change"] == history[35, 1]["change"] == "threshold"
    for step in (1, 2, 3):
        r = history[34, step]
        assert r["gain"] > r["native_gain"] + .1
        assert r["native_gain"] == pytest.approx(r["gain"] - .5 / .07 * r["delta"])


def test_audit_cannot_silently_run_on_stock(monkeypatch):
    monkeypatch.setattr(oracle, "has_patch", lambda: False)
    with pytest.raises(RuntimeError, match="ABI 1"):
        oracle.audit()


@pytest.mark.skipif(not oracle.has_patch(), reason="Requires native BoostPaths ABI 1")
def test_native_zero_and_negative_bins_and_no_positive_gain(monkeypatch):
    X, y = oracle._fixture(34)
    history = oracle._fit(X, y, "history")
    pred = history.predict(X, raw_score=True, num_threads=1)
    # Moving a level onto zero changes LightGBM's bin representation and
    # threshold values near zero, but preserves every nontrivial partition.
    for offset in (1, 3, 6, 7):
        shifted = oracle._fit(X - offset, y, "history")
        observed = shifted.predict(X - offset, raw_score=True, num_threads=1)
        np.testing.assert_allclose(observed, pred, rtol=0., atol=1e-12)
    monkeypatch.setattr(oracle, "LAMBDA", 10.)
    stopped = oracle._fit(X, y, "zero")
    assert stopped.current_iteration() == 2
    assert stopped.dump_model()["tree_info"] == history.dump_model()["tree_info"][:2]
