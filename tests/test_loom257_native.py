"""Verify the native CatBoost control on synthetic rows only."""
from copy import deepcopy

import numpy as np
import pytest

from research.gate252 import arena, search
from research.loom257 import data, native


@pytest.mark.parametrize("with_cats", [False, True])
def test_native_prefix_and_serialized_replay(monkeypatch, tmp_path, with_cats):
    rng = np.random.default_rng(257011)
    n = 640
    fields = [rng.normal(size=n) for _ in range(4)]
    cats = [1, 2] if with_cats else []
    for i, count in zip(cats, [12, 4]):
        fields[i] = rng.integers(count, size=n).astype(str)
    x, groups = arena._encode(fields, np.arange(400))
    y = (fields[0] + rng.normal(size=n) > 0).astype(np.int64)
    roles = [slice(400), slice(400, 520), slice(520, None)]
    calls = []

    def part(t, j, z, info):
        calls.append(z)
        return x[roles[z]], y[roles[z]]

    monkeypatch.setattr(data, "part", part)
    monkeypatch.setattr(native.l, "CAP", 5)
    info = dict(cats=cats, groups_x=groups)
    params = [dict(p, **(dict(cat_features=cats) if cats else {}))
              for p in search.parameters("catboost", 400)]
    doc = dict(grid={"toy": [dict(catboost=params)]}, meta={"toy": [info]})
    k = ("toy", 0, "catboost")

    def job(i, phase, expected=None):
        return native._job((*k, i), info, params[i], phase, tmp_path, expected)

    items = [job(i, "select") for i in range(6)]
    assert calls == [0, 1]*6 and not list(tmp_path.iterdir())
    trial = native._combine(k, items, doc, None)
    bad = deepcopy(trial["paths"][0])
    bad["digest"] = "0"*64
    with pytest.raises(ValueError, match="Refit changed"):
        job(0, "score", bad)
    assert 2 not in calls
    raw = [job(i, "score", p) for i, p in enumerate(trial["paths"])]
    assert len(list(tmp_path.glob("*.cbm"))) == 6
    calls.clear()
    again = [job(i, "replay", p) for i, p in enumerate(trial["paths"])]
    assert calls == [1, 2]*6
    np.testing.assert_array_equal(raw, again)
    assert native._combine(k, raw, doc, {k: trial}) == native._combine(k, again, doc, {k: trial})
    with pytest.raises(ValueError, match="Serialized prefix"):
        job(0, "replay", bad)


@pytest.mark.skipif(not data.META.exists(), reason="Run python -m research.offset256.data --fetch")
def test_six_registered_parameters():
    doc = native.protocol()
    assert len(native.keys(doc)) == 54 and doc["cap"] == 1536
    for t, j, m in native.keys(doc):
        info = doc["meta"][t][j]
        extra = {"cat_features": info["cats"]} if info["cats"] else {}
        assert doc["grid"][t][j][m] == [dict(p, **extra) for p in search.parameters(m, info["n"][0])]

def test_registration_does_not_redirect_previous_study():
    assert native.previous.CACHE != native.CACHE == native._engine.CACHE
    assert native.previous.PLAN != native.PLAN == native._engine.PLAN
    assert native.previous._job is not native._engine._job
    assert native._engine._job is native._job
    assert native._engine._combine is native._combine
