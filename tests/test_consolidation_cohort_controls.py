"""Checks for unit, fold, weight and prediction parity without primary data."""
import io
import zlib
import pickle

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from research.consolidation import cohort_controls as c


def fixture(uniform=False):
    rng = np.random.default_rng(413)
    counts = np.full(120, 3) if uniform else 1 + np.arange(120) % 4
    u = np.repeat(np.arange(len(counts)), counts)
    x = rng.normal(size=(len(u), 5))
    x[:, 1] = rng.integers(0, 7, len(x))
    x[::17, 0] = np.nan
    x[u >= 100, 1] = 50
    y = (rng.normal(size=120)[u] + .6*x[:, 2] > 0).astype(int)

    def role(a, b):
        take = (a <= u) & (u < b)
        return dict(x=x[take], y=y[take], g=u[take]//2, u=u[take])

    train, valid, query = role(0, 72), role(72, 100), role(100, 120)
    del query["y"]
    meta = dict(task="fixture", fold=0, family="toy", panel="D", cats=[1], temporal=False,
                n=[len(a["x"]) for a in (train, valid, query)])
    return meta, train, valid, query


def test_weights_assignment_and_singletons():
    meta, train, valid, _ = fixture()
    u = train["u"]
    np.testing.assert_allclose(np.bincount(u, weights=c.weights(u, True)), len(u)/len(np.unique(u)))
    np.testing.assert_array_equal(c.weights(u, False), np.ones(len(u)))
    x = c.adapters.Encoder().fit(train["x"], meta["cats"]).transform(valid["x"])
    _, assign = c.assign_groups(x, valid, 42)
    assert not set(valid["u"][assign == 0]).intersection(valid["u"][assign == 1])
    with pytest.raises(ValueError):
        c.singleton(meta, train, valid)
    train["u"] = np.arange(len(train["x"]))
    valid["u"] = np.arange(len(valid["x"])) + 1000
    assert c.singleton(meta, train, valid)["identical"]


@pytest.mark.parametrize("uniform", (False, True))
def test_blinded_comparison(monkeypatch, tmp_path, uniform):
    meta, train, valid, query = fixture(uniform)
    monkeypatch.setattr(c, "HOME", tmp_path)
    with threadpool_limits(limits=1):
        info, models = c.train_models(meta, train, valid, rounds=3)
    assert info["uniform"] == uniform
    assert set(models) == set(c.ARMS)
    assert info["replica"]
    logs = info["models"]
    assert logs["cohort"]["reduced"] > 0
    assert logs["weave"]["reduced"] == 0
    assert logs["balanced"]["reduced"] == 0
    assert logs["global"]["fraction"] == pytest.approx(len(np.unique(train["u"]))/len(train["u"]))
    for m in c.LIBRARIES:
        assert len(logs[m]["halves"]) == 2
        for half in logs[m]["halves"]:
            assert len(half["paths"]) == 6
            assert all(p["error"] < 2e-5 for p in half["paths"])
    blob = io.BytesIO()
    np.savez(blob, **models)
    path = c.path_for(meta, "plan")
    ref = dict(info, sha256=c.publish(path, blob.getvalue()))
    with pytest.raises(PermissionError):
        list(c.predict_fold(meta, valid, "plan", ref))
    with threadpool_limits(limits=1):
        records = list(c.predict_fold(meta, query, "plan", ref))
        assert records == list(c.predict_fold(meta, query, "plan", ref, replay=True))
    assert len(records) == len(c.ARMS)
    for r in records:
        m = pickle.loads(zlib.decompress(models[r["method"]].tobytes()))
        np.testing.assert_allclose(np.load(tmp_path/r["filename"]), c.predict(m, query["x"]), atol=1e-10)
    path.write_bytes(b"tamper")
    with pytest.raises(ValueError):
        list(c.predict_fold(meta, query, "plan", ref))
