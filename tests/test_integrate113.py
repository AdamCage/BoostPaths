"""Use stand-ins and read-only 100 records. No model is trained in these tests."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("numba")

from research.integrate113 import run


@pytest.fixture(scope="module")
def inputs():
    p = run.signature(False)
    return p, run.reference(p)


def standin(prior, name, stamp):
    return dict(prior, model=name, protocol=stamp, checked=8, error=0.,
                phi_hash="a"*64, unchanged_hash="b"*64)


def test_archived_coverage_and_serialization(inputs):
    p, ref = inputs
    assert len(ref) == 312 and len(run.keys(p)) == 156
    rows = [standin(ref[t, s, "compact_six"], m, "test") for t, s, m in run.keys(p)]
    run.audit(rows, p, ref, "test")
    tables = run.summarize(rows, ref)
    assert len(tables["fits"]) == 468 and len(tables["checks"]) == 156
    assert len(tables["effects"]) == 6 and len(tables["strata"]) == 12
    assert set(tables["means"].tasks) == {11, 15, 26}
    assert (tables["effects"].iloc[:2].delta == 0).all()
    reloaded = run.summarize(json.loads(run.encode(rows)), ref)
    for k in run.TABLES:
        assert tables[k].to_csv(index=False) == reloaded[k].to_csv(index=False)
    with pytest.raises(ValueError):
        run.audit(rows[1:], p, ref, "test")
    for key in ("rounds", "evaluated", "unchanged_hash", "split_hash", "error"):
        changed = deepcopy(rows)
        if key in ("rounds", "evaluated"):
            changed[0][key][5] += 1
        else:
            changed[0][key] = 1. if key == "error" else "c"*64
        with pytest.raises(ValueError):
            run.audit(changed, p, ref, "test")


def test_measure_with_fixed_predictions(monkeypatch):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 2))
    y = np.arange(30)%2
    test, yt = x[20:], y[20:]
    x, y = x[:20], y[:20]
    tr, val, groups = np.arange(15), np.arange(15, 20), np.array([0, 0])
    meta = dict(data_hash=run.digest(x, y, test, yt), split_hash=run.digest(tr, val),
                groups_hash=run.digest(groups), groups=1, seed=7)
    data = x, y, test, yt, tr, val, groups, None
    curves = [np.array([.5+i*.01]) for i in range(6)]
    rounds, weights = run.path_weights(curves, len(val))
    path = SimpleNamespace(n_estimators=1, depth=3, l2=1., learning_rate=.10, families="all",
                           decision_function=lambda x: x[:, 0])
    stub = SimpleNamespace(estimators_=[path]*6, validation_curves_=curves, rounds_=rounds,
                           weights_=weights, decision_function=path.decision_function,
                           predict_proba=lambda z: np.column_stack((expit(-z[:, 0]), expit(z[:, 0]))),
                           explain=lambda z, reference, groups: (reference[0], z[:, :1]-reference[0]))
    monkeypatch.setattr(run, "estimator", lambda *args: SimpleNamespace(fit=lambda *a, **k: stub))
    result = run.measure("geo_all", data, meta, "stamp")
    assert result["error"] < 1e-12 and result["checked"] == 8
    assert result["weights"][3] == weights[3]
    path.l2 = 3.
    with pytest.raises(ValueError, match="replacement"):
        run.measure("geo_all", data, meta, "stamp")


def test_cached_build_replay_and_checksum(inputs, tmp_path, monkeypatch):
    p, ref = inputs
    p = dict(p, tasks=p["tasks"][:4])
    ref = {k: v for k, v in ref.items() if k[0] in p["tasks"]}
    monkeypatch.setattr(run, "OUT", tmp_path/"113")
    monkeypatch.setattr(run, "signature", lambda training: p)
    monkeypatch.setattr(run, "reference", lambda _: ref)
    monkeypatch.setattr(run, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(run, "warm", lambda: None)
    monkeypatch.setattr(run.bench, "prepare", lambda t, s, c: (ref[t, s, "compact_six"], (), None))
    calls = []

    def fake(name, data, meta, stamp):
        calls.append(name)
        return standin(meta, name, stamp)

    monkeypatch.setattr(run, "measure", fake)
    run.freeze()
    _, stamp = run.locked(True)
    k = run.keys(p)[0]
    run.cache(k).write_bytes(run.encode(standin(ref[k[0], k[1], "compact_six"], k[2], stamp)))
    monkeypatch.setattr(sys, "argv", ["prog", "--build"])
    run.main()
    assert len(calls) == 23
    monkeypatch.setattr(sys, "argv", ["prog", "--replay"])
    run.main()
    assert len(calls) == 47
    monkeypatch.setattr(run, "measure", lambda *args: dict(fake(*args), raw_hash="4"*64))
    with pytest.raises(ValueError, match="Replay mismatch"):
        run.main()
    (run.OUT/"means.csv").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Changed results"):
        run.main()
