import numpy as np
import pytest
from scipy.special import expit

pytest.importorskip("lightgbm")
from boostpaths import lgb_history as h


class Labels:
    def __init__(self, y):
        self.y = y

    def get_label(self):
        return self.y


def test_history_uses_previous_increment_not_total_or_buffer_reference():
    y = np.array([0., 1., 1.])
    data = Labels(y)
    z = np.zeros(3)
    obj = h.objective(.12, 2.)
    for t, d in enumerate((np.zeros(3), np.array([.1, -.2, .5]), np.array([.2, -.1, -.2]))):
        z += d
        g, curvature = obj(z, data)
        p = expit(z)
        np.testing.assert_allclose(g, p - y - 2*d)
        np.testing.assert_allclose(curvature, p*(1-p) + (.24 if t else 0))
    fresh, _ = h.objective(.12, 2.)(z, data)
    np.testing.assert_allclose(fresh, expit(z) - y)


def test_panel_design_and_selection_ties():
    design = list(h.panels("024"))
    assert len(design) == len(set(seed for _, _, seed in design)) == 104
    assert design[0] == ("linear", 0, 24_000_000)
    assert design[-1] == ("bank", 7, 24_006_070)
    assert all(len(set(h.grid(m))) == 24 for m in h.History.methods)
    values = np.ones((24, 4))
    values[2, 1:] = 0.
    values[3, 0] = 0.
    assert h.History.picks({"history": values})["history"] == ("history", 2, 1)
    with pytest.raises(ValueError):
        h.loss(np.array([1.]), np.array([np.nan]))


def test_zero_penalty_and_manual_path_diagnostics():
    X, y, test, _, _ = h.sample("linear", 504)
    model = h.fit(X, y, h.grid("history")[0], 504, "history")
    standard = h.fit(X, y, h.grid("standard")[0], 504, "standard")
    np.testing.assert_allclose(h.predict(model, test, 120), h.predict(standard, test, 120), atol=1e-8)
    path = np.stack([h.predict(model, X, t) for t in range(1, 21)])
    steps = np.diff(path, axis=0, prepend=np.zeros((1, len(X))))
    stats = h.diagnostics(model, X, y, 20)
    assert stats["trees"] == 20
    assert stats["train_loss"] == pytest.approx(h.loss(y, path[-1]))
    assert stats["C"] == pytest.approx(np.sum(np.diff(steps, axis=0)**2)/len(X))
    assert stats["opposed"] == 0.
    assert sum(i*c for i, c in enumerate(stats["size_hist"])) == 20*len(X)


def test_history_matches_newton_leaves():
    X, y, *_ = h.sample("interaction", 509)
    profile = h.grid("history")[2]
    model = h.fit(X, y, profile, 509, "history")
    ids = model.predict(X, pred_leaf=True, num_iteration=6, num_threads=1)
    z, d = np.zeros(len(y)), np.zeros(len(y))
    for t, leaf in enumerate(ids.T):
        k = profile.strength if t else 0.
        p = expit(z)
        grad = np.bincount(leaf, weights=p-y-k*d)
        denom = np.bincount(leaf, weights=p*(1-p)+profile.eta*k) + profile.l2
        expected = -profile.eta * grad / denom
        updated = h.predict(model, X, t+1)
        d = updated-z
        np.testing.assert_allclose(d, expected[leaf], atol=1e-7)
        z = updated


@pytest.mark.skipif(h.lgb.__version__ != "4.7.0", reason="Observed on LightGBM 4.7.0")
def test_bank_single_leaf_fallback():
    """Post-run audit of 024. A first tree without a split breaks native parity."""
    seed = 24_006_030
    X, y, *_ = h.sample("bank", seed)
    X, y = X[:550], y[:550]
    for i in (3, 15):
        native, custom = (h.fit(X, y, h.grid(m)[i], seed, m) for m in h.History.methods)
        for model in (native, custom):
            assert model.dump_model(num_iteration=1)["tree_info"][0]["num_leaves"] == 1
        np.testing.assert_allclose(h.predict(native, X, 1), np.log(y.mean()/(1-y.mean())))
        np.testing.assert_array_equal(h.predict(custom, X, 1), np.zeros(len(y)))
        assert native.num_trees() == 120 and custom.num_trees() == 1
