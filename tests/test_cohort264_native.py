"""Synthetic controls for weighted library fitting, stopping and calibration."""
from copy import deepcopy

import numpy as np
import pytest

from research.capped246.ledger import encode
from research.carte258 import run as old
from research.cohort264 import native, native_checks


def _weights(u):
    return np.array([len(u)/(len(set(u))*np.count_nonzero(u == v)) for v in u])


def _sample():
    rng = np.random.default_rng(998)
    x = rng.normal(size=(192, 4))
    x[:, 1] = rng.integers(1, 5, len(x))
    train, valid = x[:128], x[128:]
    units = np.r_[np.zeros(50, int), np.arange(1, 79)]
    others = np.r_[np.zeros(22, int), np.arange(1, 43)] + 100
    labels = (train[:, 0] > 0).astype(np.int64)
    # Reverse the signal for a short validation prefix with a long patience tail.
    stop = (valid[:, 0] < 0).astype(np.int64)
    info = dict(cats=[1], groups_x=list(range(4)), n=[128, 64], groups=[79, 43])
    return (train, labels, units, units), (valid, stop, others, others), info


@pytest.mark.parametrize("m", native.LIBS)
def test_native_weighted_prefix_and_uniform_263_control(m):
    (x, y, _, u), (v, z, _, ids), info = _sample()
    schema = native.Schema(x, info)
    params = old.frozen.grid(m, len(x))[0]
    train, valid = (schema.convert(x, m), y), (schema.convert(v, m), z)
    w, s = _weights(u), _weights(ids)
    path, model = native._path(m, params, (*train, w), (*valid, s), schema.cats, 65)
    raw = model.decision_function(valid[0])
    loss = np.logaddexp(0., (1.-2.*z)*raw)
    assert len(path["curve"]) == path["rounds"] + 50 == 51
    assert path["kept"] == 1
    assert path["checked"] == pytest.approx(np.average(loss, weights=s), abs=1.e-12)
    assert abs(path["best"] - loss.mean()) > 2.e-5
    uniform, control = native._path(m, params, (*train, np.ones_like(w)),
                                     (*valid, np.ones_like(s)), schema.cats, 65)
    previous = old.fit(m, params, train, valid, schema, cap=65)[0]
    assert uniform == previous
    assert not np.allclose(raw, control.decision_function(valid[0]))


def test_two_fits_recompute_only_training_and_validation(monkeypatch):
    train, valid, info = _sample()
    x, y, _, u = train
    v, z, g, ids = valid
    key = ("circor", 0, "lightgbm")
    grid = old.frozen.grid(key[2], len(y))
    calls = []

    def part(task, j, role, meta):
        assert (task, j) == key[:2] and meta is info and role in (0, 1)
        calls.append(role)
        return (train, valid)[role]

    models = []
    path = native._path

    def capture(*args):
        trace, model = path(*args)
        models.append(model)
        return trace, model

    monkeypatch.setattr(native.data, "part", part)
    monkeypatch.setattr(native, "_path", capture)
    a, first, cpu, predict = native.fit(*key, grid, info)
    _, again, repeat_cpu, repeat = native.fit(*key, grid, info)
    assert calls == [0, 1, 0, 1] and len(models) == 24
    assert cpu > 0 and repeat_cpu > 0 and encode(first) == encode(again)
    assert np.array_equal(a, x) and np.array_equal(predict(v), repeat(v))
    native_checks.validate(key, first, grid, info)
    schema = native.Schema(x, info)
    cluster, side = native.halves(v, g)
    assert first["fold"] == native.digest(cluster, side)
    predictions = []
    for i, trace in enumerate(first["traces"]):
        stop = side == i
        w, s, c = _weights(u), _weights(ids[stop]), _weights(ids[~stop])
        assert trace["weight_hashes"] == dict(train=native.digest(w), stop=native.digest(s),
                                             calibrate=native.digest(c))
        use = models[i*6:(i+1)*6]
        raw = np.mean([m.decision_function(schema.convert(v, key[2])) for m in use], axis=0)
        base = np.mean([m.decision_function(schema.convert(x, key[2])) for m in use], axis=0)
        mu = np.average(base, weights=w)
        assert trace["mu"] == pytest.approx(mu)
        assert trace["digest"] == native.digest(raw[~stop])
        mass = np.bincount(cluster[~stop], weights=c)
        size = c.sum()**2 / (mass @ mass)
        assert trace["effective"] == pytest.approx(size)
        expected = np.average(np.logaddexp(0., (1.-2.*z[~stop])*raw[~stop]), weights=c)
        assert trace["start"] == pytest.approx(size * expected)
        predictions.append(mu + trace["b"] + (raw-mu)*trace["w"])
    np.testing.assert_allclose(predict(v), np.mean(predictions, axis=0), atol=1.e-13, rtol=0.)
    changed = deepcopy(first)
    changed["traces"][0]["weight_hashes"]["stop"] = "0"*64
    with pytest.raises(ValueError, match="weights"):
        native_checks.validate(key, changed, grid, info)
