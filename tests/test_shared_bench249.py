"""Reproduce the external sources of 249, with offline guards for synthetic cases."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from research.shared249 import bench as b


# Width, size of common test, positives there, hash of all ordered arrays.
EXPECTED = {
    "chartup": (8, 27800, 9488, "99070dcae7b68f7322f6b9506da84a863fb2f833c92a2f4b3e67bbb88e83bcd7"),
    "windmake": (7, 947, 303, "440abcd2a3eb8fa1efde1f168e1e83f58174ebd5e01ee80fa87d71f4fedaf381"),
    "forecastus": (16, 8774, 3841, "c5018572c1df8b67c17c8ccf7288653df4baceeb57d4fbb90a1a6a9ad43fed86"),
    "cycleway": (17, 8585, 2640, "5caf409aa02bae98a4bc0a55bc7bc43e548e0004170a477b8986fe78075725aa"),
    "fuelcut": (18, 676, 360, "f92bea3dc61a420b96c151b2f446b3012d3b2805095b7623d4987a81947ee15b"),
    "tranlake": (5, 124, 70, "e13415b332238792de53552bac734c09d04e14b697d8145ab4be4f4ec08fb3bd"),
    "ansett": (23, 1170, 579, "2fcf787c00746f1487983cdfed7532115f9ed4c117a22ecd278844f70de0a002"),
}
cached = pytest.mark.skipif(any(not b._path(f).is_file() for f in b.SOURCES),
                            reason="Requires python -m research.shared249.bench --fetch")


def test_offline_and_guardrails(monkeypatch):
    assert tuple(EXPECTED) == b.TASKS
    assert len({b._path(k) for k in b.SOURCES}) == len(b.SOURCES)
    monkeypatch.setattr(b, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    monkeypatch.setattr(b, "CACHE", b.CACHE / "absent")
    for bad in [True, ".0", 3, 0., -1, None]:
        with pytest.raises(ValueError):
            b.load("windmake", bad)
    with pytest.raises(ValueError):
        b.load("unknown")
    with pytest.raises(FileNotFoundError):
        b.load("ansett")
    with pytest.raises(ValueError, match="SHA-256"):
        b._check("windmake", b.Path(__file__))


def test_float32_crossing_and_empty_class(monkeypatch):
    x = np.arange(1500.).reshape(300, 5)
    y = np.arange(300)%2
    monkeypatch.setitem(b._BUILDERS, "chartup", lambda j: (x, y, np.arange(300)//100))
    x[250] = x[0]
    x[250, 0] = -0.
    x[250, 1] += 1.e-10
    with pytest.raises(ValueError, match="Cross-role"):
        b.load("chartup")
    x[250, 1] = 100
    y[100:200] = 1
    with pytest.raises(ValueError, match="Invalid partition"):
        b.load("chartup")


def test_history_never_crosses_gaps_or_parts():
    d = pd.DataFrame(dict(unit=["x"]*8, t=[0, 1, 2, 4, 5, 6, 7, 8], a=np.arange(8)))
    role = np.array([0]*5 + [1]*3)
    x = b._lag(d, ["unit"], "t", ["a"], (1, 2), role)
    assert role.tolist() == [-1, -1, 0, -1, -1, -1, -1, 1]
    np.testing.assert_array_equal(x[role >= 0], [[1, 0], [6, 5]])


def test_chart_is_computed_from_past_ranks_not_lifetime_summaries(monkeypatch):
    dates = pd.date_range("2014-01-04", periods=6, freq="7D").strftime("%m/%d/%Y")
    d = pd.DataFrame(dict(week_id=np.repeat(dates, 100), week_position=np.tile(np.arange(1, 101), 6),
                          song_id=np.tile(np.arange(100), 6), peak_position=1, weeks_on_chart=10))
    monkeypatch.setattr(b, "_read", lambda *a, **k: d.copy())
    x, y, role = b._chartup(0)
    d.loc[[500, 501], "song_id"] = [1, 0]
    d["peak_position"], d["weeks_on_chart"] = 99, 90
    changed, later, again = b._chartup(0)
    np.testing.assert_array_equal(again, role)
    np.testing.assert_array_equal(x[role >= 0], changed[role >= 0])
    assert (role == 1).sum() == 100
    assert not y[401] and later[401]
    assert x[401, 3:].tolist() == [2]*5


def test_site_connectivity_includes_project_and_transitive_neighbours():
    d = pd.DataFrame(dict(latitude=[0., 10., 10.06, 10.12, 10.25], longitude=1.,
                          project_name=["a", "a", "b", "c", "d"]))
    sites = b._sites(d)
    assert len(set(sites[:4])) == 1 and sites[4] != sites[0]


@cached
@pytest.mark.parametrize("task", EXPECTED)
def test_frozen_sources(task):
    width, length, ones, digest = EXPECTED[task]
    h, outer, inner = sha256(), set(), set()
    fields = b.FIELD_GROUPS.get(task, range(width))
    assert len(fields) == width and set(fields) == set(range(len(set(fields))))
    assert len(set(fields)) >= 4
    for j in range(3):
        x, y, tr, va, te = b.load(task, j)
        assert x.dtype == np.float64 and x.shape == (len(y), width)
        assert np.isfinite(x).all() and np.isfinite(x.astype("f4")).all()
        assert all(obj.dtype == np.int64 for obj in [y, tr, va, te])
        assert len(te) == length and y[te].sum() == ones
        assert all(len(i) >= 100 and set(y[i]) == {0, 1} for i in [tr, va, te])
        np.testing.assert_array_equal(np.sort(np.r_[tr, va, te]), np.arange(len(y)))
        # A second collision check using sets instead of sorting void views.
        z = x.astype("<f4")
        z[z == 0] = 0.
        seen = set()
        for i in (tr, va, te):
            part = set(map(bytes, z[i]))
            assert part.isdisjoint(seen)
            seen.update(part)
        if task != "windmake":
            # Year plus month or ISO week (year alone for fuel).
            t = x[:, 0] if task == "fuelcut" else x[:, 0]*100+x[:, 1]
            assert t[tr].max() < t[va].min() and t[va].max() < t[te].min()
        outer.add(sha256(x[te].tobytes()+y[te].tobytes()).digest())
        inner.add(sha256(x[va].tobytes()+y[va].tobytes()).digest())
        for a in (x, y, tr, va, te):
            h.update(a.tobytes())
    assert len(outer) == 1 and len(inner) == 3
    assert h.hexdigest() == digest
