import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("lightgbm")

from boostpaths import holdout as h
from boostpaths.worlds import generate


def test_folds_and_seeds():
    y = np.arange(351) % 2
    coverage = np.zeros(len(y))
    seeds = set()
    for f in range(5):
        a, b, seed = h.split_info("wdbc", y, f)
        coverage[b] += 1
        seeds.add(seed)
        for t, v in h.folds(y[a], 3, seed):
            assert not set(a[t]) & set(a[v])
            assert set(a[t]) | set(a[v]) == set(a)
            assert not set(a) & set(b)
    assert np.all(coverage == 1) and len(seeds) == 5


@pytest.mark.parametrize("method", h.METHODS)
def test_prefix_replay(method):
    data = generate("interaction", 400, 862001)
    X, y = data.X, data.y
    model = h.fit(method, 16, X[:300], y[:300], 232, 128)
    scores = h.prefixes(method, model, X[300:])
    short = h.fit(method, 16, X[:300], y[:300], 232, 40)
    expected = (h.engines.margin(method, short, X[300:]) if method == "lightgbm"
                else short.margin(X[300:]))
    np.testing.assert_allclose(scores[:, 4], expected, atol=1e-10, rtol=0)


def test_constant_lightgbm_uses_last_available_margin():
    y = np.arange(75) % 3 == 0
    X = np.zeros((len(y), 4))
    model = h.fit("lightgbm", 0, X, y.astype(int), 232, 128)
    assert model.num_trees() == 1
    np.testing.assert_allclose(h.prefixes("lightgbm", model, X), -np.log(2))


def test_grid_ties_and_rejection():
    scores = np.ones((5, 24, 16))
    assert h.select(scores) == [(0, 0)] * 5
    scores[:, 1, 6:] = scores[:, 2, :] = .5
    assert h.select(scores) == [(1, 6)] * 5
    scores[0, 2, 0] = np.nan
    with pytest.raises(ValueError):
        h.select(scores)
    scores[0, 2, 0] = .5
    scores[2, 3, 0] = .3
    with pytest.raises(AssertionError):
        h.select(scores)


def test_task_weights_and_sequential_rule():
    rows = [dict(task=name, n=100+i, history=.3, zero=.305, standard=.305,
                 lightgbm=.31 if i < 11 else .29, shuffle=.305)
            for i, name in enumerate(h.TASKS)]
    result = h.summarize(rows, [])
    assert result["contrasts"]["lightgbm"]["mean"] == pytest.approx(0.)
    assert not result["contrasts"]["zero"]["confirmatory"]
    assert not result["all_passed"]
    for row in rows:
        row["lightgbm"] = .31
    assert h.summarize(rows, [])["all_passed"]


def test_inner_training_uses_only_allowed_rows(monkeypatch):
    x = np.arange(300).reshape(-1, 1)
    y = np.arange(len(x)) % 2
    seen = []

    def spy(method, p, X, target, seed, rounds):
        seen.append((method, p, seed))
        return set(X.ravel())

    def margins(method, model, X):
        assert not model.intersection(X.ravel())
        assert len(model) + len(X) == len(x)
        return np.zeros((len(X), 16))

    monkeypatch.setattr(h, "fit", spy)
    monkeypatch.setattr(h, "prefixes", margins)
    scores = h.tune(x, y, 675)
    assert len(seen) == 3*96
    np.testing.assert_allclose(scores, np.log(2))
