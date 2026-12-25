"""056. Verify paired clustering, simulation targets and the design boundary."""

import numpy as np
import pytest
from scipy.special import logit

from boostpaths import risk_analysis as a, risk_worlds as w, risk_run as run


def test_recover_risk():
    p = np.array([0.01, 0.5, 0.75, 0.9])
    z = logit(p)
    val = w.measures(p, z)
    assert abs(val["excess"]) < 1e-14 and abs(val["excess_brier"]) < 1e-14
    assert w.measures(p, z + 1)["excess"] > 0
    assert np.isfinite(w.expected(p, np.array([1e4, -1e4, 0.0, 0.0])))
    with pytest.raises(ValueError):
        w.measures(p, z[:-1])


def test_replication_unit():
    d = np.zeros((6, 64))
    d[:, 0] = np.arange(6)
    r = a.estimate(d)
    assert r["mean"] == pytest.approx(d.mean())
    assert r["se"] == pytest.approx(np.sqrt(np.square(np.arange(6) / 64).sum()) / 6)
    assert r["leave_min"] == pytest.approx(d[:-1].mean())
    assert r["leave_max"] == pytest.approx(d[1:].mean())
    d[:] = np.arange(6)[:, None]
    assert a.estimate(d)["se"] == 0  # no repeated-sampling uncertainty inside the worlds
    with pytest.raises(ValueError):
        a.estimate(d[:, :-1])


def test_worlds():
    run.check_config()
    assert len(run.grid()) == 384 and len(run.METHODS) == 15
    for m in w.WORLDS:
        s = w.draw(m, 0)
        np.testing.assert_array_equal(w.truth(s.query, m), s.prob)
        np.testing.assert_array_equal(w.truth(s.query[:, :10], m), s.prob)
        assert s.query.shape == (16384, 100) and s.y.shape == (2048,)
        assert s.x.shape == (2048, 100) and not np.shares_memory(s.x, s.query)
        if m == "proxy":
            np.testing.assert_array_equal(w.truth(s.drift, m), s.prob)
            assert np.corrcoef(s.query[:, 0], s.query[:, 2])[0, 1] > 0.95
            assert abs(np.corrcoef(s.drift[:, 0], s.drift[:, 2])[0, 1]) < 0.05
        else:
            assert s.drift is None
    with pytest.raises(ValueError):
        a.validate([])
