"""Use artificial inputs throughout, including the archive and interrupted-run tests."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import sys

import numpy as np
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("xgboost")
pytest.importorskip("numba")

from research.matched103 import run


def toy(task, seed, categorical):
    rng = np.random.default_rng(42 if task == "a" else 71)
    x = rng.normal(size=(120, 6))
    y = (rng.random(120) < .4).astype(np.int8)
    x, y, test, yt = x[:92], y[:92], x[92:], y[92:]
    tr, val = run.bench.previous.split(x, y, seed)
    groups = np.arange(x.shape[1])
    meta = dict(task=task, seed=seed, n_train=len(x), n_test=len(test), categorical=0,
                features=x.shape[1], groups=len(groups), split_hash=run.digest(tr, val),
                data_hash=run.digest(x, y, test, yt), rows_hash="a"*64, native_hash="b"*64,
                groups_hash=run.digest(groups))
    return meta, (x, y, test, yt, tr, val, groups, None), None


@pytest.mark.parametrize("name", run.NAMES)
def test_curves_and_control_match_100_and_explicit_prefixes(monkeypatch, name):
    monkeypatch.setattr(run.baselines, "MAX_ROUNDS", 18)
    monkeypatch.setattr(run.baselines, "PATIENCE", 4)
    meta, inputs, _ = toy("a", run.SEED, False)
    x, y, test, yt, tr, val, *_ = inputs
    result = run.measure(name, inputs, meta, "stamp")
    run.validate(result, "stamp")
    model, base = run.bench.fit(name, x, y, tr, val, run.SEED)
    assert base["curves_hash"] == result["curves_hash"]
    assert base["evaluated"] == result["evaluated"]
    assert max(result["max_loss_error"]) < (1e-6 if name == "xgboost" else 1e-11)
    raw = model.decision_function(test)
    old = result["original"]
    assert old["raw_hash"] == run.digest(raw)
    assert old["rounds"] == base["rounds"] and old["weights"] == base["weights"]
    assert old["logloss"] == run.bench.previous.metrics(raw, yt)["logloss"]
    # Independent reference, request every prefix from each refit separately.
    settings = run.bench.configs(name, len(tr), run.SEED)
    curves, traces, labels, _ = run.tune(name, settings, x, y, tr, val, run.TailBoost())
    w, *_ = run.solve_prefixes(curves, traces, labels, .5, .5)
    weights, tails = run.factor_prefixes(w, list(map(len, curves)), .99)
    assert run.digest(*tails) == result["tail_hash"]
    expected = np.zeros(len(test))
    for z, tail, config in zip(weights, tails, settings, strict=True):
        m = run.baselines._train(name, config, x, y, len(tail))[0]
        f = np.zeros(len(test))
        for n, weight in enumerate(tail, 1):
            if name == "catboost":
                raw = m.predict(test, ntree_end=n, thread_count=1, prediction_type="RawFormulaVal")
            elif name == "lightgbm":
                raw = m.predict(test, num_iteration=n, raw_score=True, num_threads=1)
            else:
                raw = m.inplace_predict(test, iteration_range=(0, n), predict_type="margin")
            f += weight*raw.astype(float)
        expected += z*f
    predict, *_ = run.fit(name, x, y, tr, val)
    observed = predict(test)
    assert run.digest(observed) == result["raw_hash"]
    np.testing.assert_allclose(expected, observed, atol=1e-12, rtol=0.)


def test_lightgbm_rounds_without_splits():
    x = np.ones((100, 4))
    y = (np.arange(100) % 3 == 0).astype(np.int8)
    params = run.bench.configs("lightgbm", 100, run.SEED)[0]
    model, _, count = run.train("lightgbm", params, x, y, 5)
    assert count == [1]*5
    scores = list(run.prefixes("lightgbm", model, count, x, 5))
    assert len(scores) == 5
    for s in scores:
        np.testing.assert_allclose(s, np.log(y.mean()/(1-y.mean())))


def test_cap_only_applies_to_mixture(monkeypatch):
    rng = np.random.default_rng(84)
    x = rng.normal(size=(4800, 3))
    y = rng.integers(0, 2, size=len(x))
    tr, val = np.arange(400), np.arange(400, 4800)
    params = run.bench.configs("xgboost", len(tr), run.SEED)
    monkeypatch.setattr(run.baselines, "MAX_ROUNDS", 2)
    c, traces, labels, _ = run.tune("xgboost", params[:1], x, y, tr, val, run.TailBoost())
    assert traces[0].shape == (2, 4096)
    np.testing.assert_array_equal(labels, y[val][run._trace_rows(len(val), True)])
    _, curve = run.baselines._train("xgboost", params[0], x[tr], y[tr], 2, (x[val], y[val]))
    np.testing.assert_array_equal(c[0], curve)


def fake_measure(name, inputs, meta, stamp):
    h = "3"*64
    bits = dict(raw_hash=h, pred_hash=h, weights=[1., 0., 0., 0., 0., 0.],
                rounds=[2]*6, auc=.6, brier=.24, logloss=.52)
    return dict(**meta, protocol=stamp, model=name, evaluated=[6]*6, curves_hash=h,
                traces_hash=h, trace_rows=18, tail_hash=h, gap=.1, iterations=12,
                cpu=.5, predict=.001, max_loss_error=[0.]*6,
                original=bits, **dict(bits, logloss=.49 if meta["task"] == "a" else .53))


def test_cache_archive_and_replay(monkeypatch, tmp_path):
    p = dict(tasks=["a", "b"], rows={"a": 120, "b": 120}, categorical_tasks=[], parent="foo")
    monkeypatch.setattr(run, "signature", lambda training: p)
    monkeypatch.setattr(run, "ROOT", tmp_path/"103")
    monkeypatch.setattr(run.bench, "ROOT", tmp_path/"100")
    monkeypatch.setattr(run.bench, "prepare", toy)
    monkeypatch.setattr(run, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(run, "measure", fake_measure)
    run.freeze()
    _, stamp = run.locked(False)
    monkeypatch.setattr(sys, "argv", ["prog", "--build"])
    run.main()
    assert len(list(run.ROOT.glob("*.part"))) == 6
    monkeypatch.setattr(run, "measure", lambda *args: pytest.fail("unexpected recomputation"))
    rows = run.execute(p, stamp, workers=2)
    archive = {(r["task"], r["model"]): dict(r, **r["original"]) for r in rows}
    for t in p["tasks"]:
        archive[t, "tail"] = dict(archive[t, "catboost"], model="tail", logloss=.5)
    run.audit(rows, p, stamp, archive)
    tables = run.summarize(rows, archive)
    assert len(tables["tasks"]) == 14 and len(tables["means"]) == 7
    assert len(tables["effects"]) == 6
    np.testing.assert_allclose(tables["effects"].delta, [-.01, -.01]*3)
    for key in ("curves_hash", "data_hash", "split_hash", "raw_hash", "logloss"):
        changed = deepcopy(archive)
        changed["a", "catboost"][key] = "4"*64 if key.endswith("hash") else .33
        with pytest.raises(ValueError):
            run.audit(rows, p, stamp, changed)
    run.bench.ROOT.mkdir()
    (run.bench.ROOT/"checksums.json").write_bytes(b"{}")
    monkeypatch.setattr(run, "parent_archive", lambda _: archive)
    run.main()
    assert not list(run.ROOT.glob("*.part"))
    monkeypatch.setattr(sys, "argv", ["prog", "--replay"])
    monkeypatch.setattr(run, "measure", lambda *args: dict(fake_measure(*args), cpu=2.))
    run.main()
    monkeypatch.setattr(run, "measure", lambda *args: dict(fake_measure(*args), brier=.01))
    with pytest.raises(ValueError, match="Replay mismatch"):
        run.main()
    (run.ROOT/"means.csv").write_bytes(b"oops")
    with pytest.raises(ValueError, match="Changed result files"):
        run.main()
