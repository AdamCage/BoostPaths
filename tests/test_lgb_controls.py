import numpy as np
import pytest

pytest.importorskip("lightgbm")
from boostpaths import lgb_history as h
from boostpaths.lgb_controls import Controls


def test_per_fit_permutation_preserves_empirical_distribution():
    v = np.arange(30.)
    draw = Controls.center("shuffle", 98)
    a, b = draw(v), draw(v)
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(np.sort(a), v)
    np.testing.assert_array_equal(a, Controls.center("shuffle", 98)(v))
    np.testing.assert_array_equal(Controls.center("zero", 98)(v), np.zeros_like(v))
    assert Controls.center("history", 98) is None


def test_matched_and_fixed_picks():
    errors = {name: np.ones((24, 4)) for name in Controls.methods}
    errors["history"][5, 1] = 0.
    picks = Controls.picks(errors)
    assert picks["zero"] == ("zero", 0, 0)
    assert picks["matched_zero"] == ("zero", 5, 1)
    assert picks["matched_shuffle"] == ("shuffle", 5, 1)
    for m in Controls.methods:
        method, i, j = picks["fixed_" + m]
        assert method == m and h.PREFIXES[j] == 80
        assert h.grid(m)[i] == h.Profile(.12, 15, 10, 1., 0., 0., 0. if m == "standard" else .5)


def test_shared_null_and_control_shapes():
    X, y, *_ = h.sample("credit", 819)
    errors, chosen, parity = h.tune(Controls, X, y, 819)
    assert parity < 1e-6
    assert len(chosen) == 10
    for method in ("zero", "shuffle"):
        np.testing.assert_array_equal(errors[method][::3], errors["history"][::3])
        assert not np.array_equal(errors[method][1::3], errors["history"][1::3])
        assert chosen["matched_" + method][1] == chosen["history"][1]
