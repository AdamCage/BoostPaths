"""092 verifies disjoint cohorts, not model performance."""

import hashlib
import os

import numpy as np
import pandas as pd
import pytest

from research.holdout088 import panel as previous
from research.large092 import panel


def test_key_union_and_label_independence(monkeypatch):
    s = previous._SOURCES["vehicleloan"]
    idx = np.arange(53_000)
    frame = pd.DataFrame({col: idx for col in (*s.features, *panel._KEYS["vehicleloan"])})
    frame[s.label] = idx % 2
    old = frame.sample(n=20_000, random_state=88000)
    rest = frame.drop(index=old.index).index
    cols, key = list(s.features), list(panel._KEYS["vehicleloan"])
    # The first three fresh rows match X only, proxy only and both, respectively.
    for i in [0, 2]:
        frame.loc[rest[i], cols] = old.iloc[i][cols]
    for i in [1, 2]:
        frame.loc[rest[i], key] = old.iloc[i][key]
    frame.loc[rest[4], key] = frame.loc[rest[3], key]
    monkeypatch.setattr(panel, "_eligible", lambda *_: frame)
    used, fresh, counts = panel._cohorts("vehicleloan")
    assert counts == dict(eligible=53000, remaining=33000, profile=2, key=2, both=1,
                          repeated=1, capped=0, retained=32996)
    assert used.index.equals(old.index) and not fresh.index.intersection(rest[:3]).size
    assert len(fresh.index.intersection(rest[3:5])) == 1
    frame[s.label] = 1 - frame[s.label]
    again, second, _ = panel._cohorts("vehicleloan")
    assert again.index.equals(used.index) and second.index.equals(fresh.index)


def test_row_limits(monkeypatch):
    s = previous._SOURCES["motorcycle"]
    idx = np.arange(220_013)
    frame = pd.DataFrame({col: idx for col in (*s.features, "rownames")})
    monkeypatch.setattr(panel, "_eligible", lambda *_: frame)
    old, fresh, counts = panel._cohorts("motorcycle")
    assert len(fresh) == 200_000 and counts["capped"] == 13
    assert not old.index.intersection(fresh.index).size
    frame = frame.iloc[:50_000]
    with pytest.raises(ValueError, match="30,001"):
        panel._cohorts("motorcycle")


def test_unseen_levels_do_not_influence_dictionary_and_collisions_are_rejected(monkeypatch):
    s = previous._SOURCES["motorcycle"]
    fresh = pd.DataFrame({col: [1, 2, 3] for col in s.features})
    fresh["kon"] = ["a", "b", "c"]
    old = fresh.iloc[[2]].assign(kon="d")
    x, ref = panel._encode(fresh, old, np.array([0, 1]))
    assert x.shape == (3, 7)
    np.testing.assert_array_equal(x[-1, -2:], [0.0, 0.0])
    np.testing.assert_array_equal(x[-1], ref[0])
    fresh[s.label] = [1, 0, 1]
    monkeypatch.setattr(panel, "_cohorts", lambda _: (old, fresh, {}))
    monkeypatch.setattr(panel, "_partition", lambda *_: (np.array([0, 1]), np.array([2])))
    with pytest.raises(ValueError, match="profile used in 088"):
        panel.load_split("motorcycle", 92011)


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_092_AUDIT") != "1", reason="needs four public sources")
def test_disjoint_from_all_088_splits(monkeypatch):
    digest = hashlib.sha256()
    expected = {
        "vehicleloan": (180605, 1514, 7602, 72, 15844),
        "kickfund": (57765, 7770, 0, 0, 0),
        "airservice": (95679, 0, 4151, 0, 9657),
        "motorcycle": (42474, 0, 0, 0, 0),
    }
    assert panel.tasks() == list(expected)
    for name in panel.tasks():
        source = previous._SOURCES[name]
        raw = previous._read(source)
        with monkeypatch.context() as patch:
            patch.setattr(previous, "_read", lambda _: raw.copy())
            old, fresh, info = panel._cohorts(name)
            assert tuple(info[k] for k in ("retained", "profile", "key", "both", "repeated")) == expected[name]
            exact, _ = previous._prepare(name)
            pd.testing.assert_frame_equal(old[list(source.features)], exact)
            assert len(old) == 20_000 and not old.index.intersection(fresh.index).size
            keys = [panel._KEYS[name]]
            if name == "kickfund":
                keys.extend([("name_key",), ("desc_key",)])
            if name == "vehicleloan":
                keys.append(("uniqueid",))
            for key in keys:
                assert not fresh.duplicated(list(key)).any()
                assert fresh.merge(old, how="inner", on=list(key)).empty
            assert fresh.merge(old, how="inner", on=list(source.features)).empty
            patch.setattr(panel, "_cohorts", lambda _: (old, fresh, info))
            x, y, test, yt = panel.load_split(name, 92011)
            assert len(y) + len(yt) == expected[name][0]
            assert x.shape[1] == test.shape[1] <= 150
            assert np.isfinite(x).all() and np.isfinite(test).all()
            assert set(y) == set(yt) == {0, 1}
            assert not np.isin(panel._profile_keys(test), panel._profile_keys(x)).any()
            new = panel._profile_keys(np.vstack((x, test)))
            for seed in [88011, 88012, 88013]:
                a, _, b, _ = previous.load_split(name, seed)
                assert a.shape[1] == x.shape[1]
                assert not np.isin(new, panel._profile_keys(np.vstack((a, b)))).any()
            for array in (x, y, test, yt):
                digest.update(str((array.shape, array.dtype.str)).encode())
                digest.update(np.ascontiguousarray(array).view("u1"))
    assert digest.hexdigest() == "a77b3fb7d30a60153432e01bda9fa1f4bc09fae8c5ba5cc52de042a590624593"
