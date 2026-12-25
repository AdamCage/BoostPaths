import numpy as np
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("numba")
from boostpaths import shuffle_draws as s


def test_separate_rng_streams():
    streams = [list(s.fresh_seeds(i, f, m)) for i in range(22) for f in range(5)
               for m in ("shuffle", "lightgbm")]
    assert len(set(np.ravel(streams))) == len(streams)*s.REPS


def test_telescope_and_probability_average():
    y = np.array([0, 1, 0, 1])
    rng = np.random.default_rng(44)
    old = rng.standard_normal((5, 4))
    z = rng.standard_normal((2*s.REPS+2, 4))
    metrics, a, b = s.decompose(y, old, z)
    np.testing.assert_allclose(sum(metrics[k] for k in s.PARTS), metrics["observed"])
    np.testing.assert_allclose(metrics["fresh"], (a-b).mean(axis=0))
    prob = (1/(1+np.exp(-z[:s.REPS]))).mean(axis=0)
    np.testing.assert_allclose(metrics["S_ensemble"], -np.log(np.where(y, prob, 1-prob)))
    assert np.all(metrics["S_ensemble"] <= metrics["S_mean"])
    assert np.all(metrics["L_ensemble"] <= metrics["L_mean"])
    with pytest.raises(ValueError):
        s.decompose(y, old, z[:-1])


def test_reproduction_and_zero_strength(monkeypatch):
    x = np.arange(600, dtype=float).reshape(200, 3)
    y = (np.arange(200) % 3 == 2).astype(int)
    name = s.TASKS[0]
    monkeypatch.setattr(s, "load_task", lambda task: (x, y))
    train, te, state = s.h.split_info(name, y, 0)
    chosen = [(0, 0)]*5
    prev = s.h.refit(x[train], y[train], x[te], state, chosen)
    pred = s.fit_block((name, 0, chosen, prev))
    assert s.cost(chosen) == 6
    m, _, _ = s.decompose(y[te], prev, pred)
    np.testing.assert_array_equal(m["permuted_center"], 0.)
    np.testing.assert_allclose(m["zero_penalty"], 0, atol=1e-14)
    np.testing.assert_allclose(m["observed"], m["fresh"], atol=1e-14)
    prev[s.J, 0] += .01
    with pytest.raises(AssertionError):
        s.fit_block((name, 0, chosen, prev))


def test_symmetric_crossover():
    from boostpaths.shuffle_crossover import cross
    r = cross(1., 3., 2., 6.)
    assert r["effect_at_S"] == -1 and r["effect_at_Z"] == -3
    assert r["center"] == -2 and r["settings"] == -3
    assert r["total"] == -5
