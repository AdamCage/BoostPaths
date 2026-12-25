"""Verify sample membership separately from the training runs."""
from itertools import combinations

import numpy as np
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("numba")  # temporal_real also loads the frozen 041 treatments
from boostpaths import penalty_real as panel


@pytest.fixture(autouse=True)
def clear_calendar_cache():
    panel._window.cache_clear()
    yield
    panel._window.cache_clear()


@pytest.fixture
def artificial(monkeypatch):
    calendar = panel.real.schedule("sba", 0)
    m = np.repeat([stop-1 for _, stop in calendar.values()], [15000]+[6000]*4)
    g = np.arange(len(m), dtype=np.int32)
    X = np.column_stack((g, g % 3)).astype(float)
    y = (g % 11 == 0).astype(np.int8)
    # Repeat 100 borrowers from each earlier cohort, including near, on H.
    for j in range(4):
        earliest = 0 if j == 0 else 15000 + (j-1)*6000
        g[33000+100*j:33100+100*j] = g[earliest:earliest+100]
    monkeypatch.setattr(panel.real, "source_data", lambda source: (X, y, m, g))
    return X, y, m, g


def test_nested_train_and_shared_future_are_label_blind(artificial):
    X, y, _, _ = artificial
    before = panel.blocks("sba", 0, 1000)
    assert tuple(before) == panel.PERIODS
    small = before["train"].X[:, 0]
    assert len(small) == len(np.unique(small)) == 1000
    for n in panel.SIZES:
        big = panel.blocks("sba", 0, n)["train"].X[:, 0]
        assert len(big) == n and np.isin(small, big).all()
        small = big
    other = panel.blocks("sba", 0, 10000, 1)
    assert not np.array_equal(other["train"].X[:, 0], small)
    for role in panel.PERIODS[1:]:
        np.testing.assert_array_equal(other[role].X, before[role].X)
        np.testing.assert_array_equal(other[role].y, before[role].y)
        assert len(other[role].y) == 5000
    panel._window.cache_clear()
    y.fill(0)
    X[:, 1] = -1
    after = panel.blocks("sba", 0, 1000)
    for role in panel.PERIODS:
        np.testing.assert_array_equal(before[role].X[:, 0], after[role].X[:, 0])
        assert not after[role].y.any()


def test_group_purge_is_before_sampling_and_includes_buffer(artificial):
    _, _, _, groups = artificial
    idx = panel._indices("sba", 0, 1000, 2)
    for p, q in combinations(panel.PERIODS, 2):
        assert not np.intersect1d(groups[idx[p]], groups[idx[q]]).size
    assert np.min(idx["holdout"]) >= 33400
    assert panel._window("sba", 0)[1]["holdout"]["available"] == 5600


def test_maturity_checks_apply_to_both_issuance_populations(artificial, monkeypatch):
    for source, windows in panel.WINDOWS.items():
        horizon = panel.real.SOURCES[source].HORIZON
        for i in range(windows):
            calendar = panel.real.schedule(source, i)
            for a, b in (("train", "validation"), ("validation", "test")):
                assert calendar[a][1] - 1 + horizon < calendar[b][0]
            assert calendar["test"][1] <= calendar["far"][0]
    invalid = panel.real.schedule("sba", 0)
    start, stop = invalid["validation"]
    invalid["validation"] = start-1, stop
    monkeypatch.setattr(panel.real, "schedule", lambda *args: invalid)
    with pytest.raises(ValueError, match="maturity"):
        panel.blocks("sba", 0, 1000)


@pytest.mark.parametrize("args", [("missing", 0, 1000), ("prosper", 2, 1000),
                                  ("sba", 0, 500), ("sba", 0, 1000, 4)])
def test_invalid_design_does_not_download(args):
    with pytest.raises(ValueError):
        panel.blocks(*args)


def test_local_sampling_and_drift_match_actual_panels(monkeypatch):
    sba = panel.real.SOURCES["sba"]
    prosper = panel.real.SOURCES["prosper"]
    if (not all((sba._CACHE / f).is_file() for f in sba._ARRAYS)
            or not (prosper._CACHE / prosper._FILE).is_file()):
        pytest.skip("Optional aggregate check requires both local credit datasets")
    for dataset in (sba, prosper):
        monkeypatch.setattr(dataset, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    samples = panel.sampling_rows()
    rows = panel.drift_rows()
    assert len(samples) == 256 and len(rows) == 64
    assert [(a["source"], a["window"], a["n"], a["repeat"], a["events"])
            for a in samples if not a["eligible"]] == [("sba", 12, 1000, 2, 0)]
    assert panel.blocks("sba", 12, 1000, 2)["train"].y.sum() == 0
    for src, total in panel.WINDOWS.items():
        X, y, month, group = panel.real.source_data(src)
        assert np.isfinite(X).all()
        for w in range(total):
            cal = panel.real.schedule(src, w)
            # Independently reconstruct eligible rows without partition().
            seen = set()
            role = 0
            for name, (begin, end) in cal.items():
                raw = np.flatnonzero((month >= begin) & (month < end))
                available = raw[~np.isin(group[raw], list(seen))]
                seen.update(group[raw].tolist())
                if name == "near":
                    continue
                period = panel.PERIODS[role]
                row, = [a for a in rows if (a["source"], a["window"], a["period"]) == (src, w, period)]
                assert row["raw"] == len(raw) and row["available"] == len(available)
                order = np.random.default_rng([53, int(src == "prosper"), w, role, 0])
                ids = order.permutation(available)[:10000 if role == 0 else 5000]
                assert 0 < row["events"] == y[ids].sum() < row["n"] == len(ids)
                if role == 0:
                    train_rate = y[ids].mean()
                    for rep in range(4):
                        rng = np.random.default_rng([53, int(src == "prosper"), w, 0, rep])
                        seq = rng.permutation(available)
                        for n in (1000, 3000, 5000, 10000):
                            sample, = [a for a in samples if (a["source"], a["window"], a["n"],
                                                              a["repeat"]) == (src, w, n, rep)]
                            assert sample["events"] == y[seq[:n]].sum()
                            assert sample["groups"] == len(np.unique(group[seq[:n]]))
                assert row["rate_change"] == y[ids].mean() - train_rate
                assert (row["psi_mean"] > 0) == (row["ks_mean"] > 0) == (role != 0)
                role += 1
