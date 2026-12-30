"""135. Check instrumentation, two path removals and byte counts on a toy sample."""
from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("lightgbm")
pytest.importorskip("numba")
from research.scale135 import run
from boostpaths.paired import PairedTableBoost


@pytest.fixture(scope="module")
def example():
    rng = np.random.default_rng(591)
    a = rng.normal(size=(288, 9))
    y = (a[:, 0]*a[:, 2]+a[:, 1]+rng.normal(size=len(a)) > 0).astype(np.int64)
    x, b, test, yt, val = a[:256], y[:256], a[256:], y[256:], np.arange(56)
    cfg = dict(random_state=run.SEED, n_estimators=7)
    model = run.AdaptiveTableBoost(**cfg)
    before, info = run.profile(model, x, b, val)
    plain = run.AdaptiveTableBoost(**cfg).fit(x, b, validation_indices=val)
    paired = PairedTableBoost(**cfg).fit(x, b, validation_indices=val)
    return model, plain, paired, before, info, x, test, yt


def test_unmodified_fit(example):
    model, plain, paired, before, info, x, test, _ = example
    for X in (x, test):
        np.testing.assert_array_equal(model.decision_function(X), plain.decision_function(X))
    for i in run.KEEP:
        np.testing.assert_array_equal(model.validation_curves_[i], paired.validation_curves_[i])
    assert set(before) == set(run.KEEP)
    assert len(info["curve_cpu"]) == len(info["refit_cpu"]) == 6
    assert info["trace_bytes"] == 6*7*56*8
    assert info["signs_bytes"] == 32*56*8


def test_partial_storage():
    sizes = run.storage([10, 20, 1, 2, 3, 4], 13, 3, 768)
    assert sizes == dict(trace_bytes=8*40*13, max_trace_bytes=8*6*768*13,
                         loss_block_bytes=8*20*13, signs_bytes=8*6*13)


@pytest.mark.parametrize("weight", [0., .2, 1.])
def test_two_exclusions(example, weight):
    model, _, _, before, _, x, test, yt = example
    m = deepcopy(model)
    m.weights_ = np.full(6, (1.-weight)/5)
    m.weights_[2] = weight
    raw = m.decision_function(test)
    stats = dict(raw_hash=run.digest(raw))
    direct = sum(m.estimators_[i].decision_function(test)/5 for i in run.KEEP)
    result = run.influence(m, x, test, yt, before, stats)["contrast"]
    if weight == 1.:
        assert result is None
        return
    assert result["direct_loss"] == pytest.approx(run.loss(direct, yt))
    assert result["direct_abs"] == pytest.approx(np.mean(abs(raw-direct)))
    assert (result["direct_max"] == 0) == (weight == 0.)
    assert result["smoothing_abs"] > 0
    assert result["keep_max"] > 0


def test_missing_original_leaves(example):
    model, _, _, _, _, x, test, yt = example
    model = deepcopy(model)
    after = {i: [step.tree.values for step in model.estimators_[i].steps_] for i in run.KEEP}
    stats = dict(raw_hash=run.digest(model.decision_function(test)))
    with pytest.raises(ValueError, match="six-vote"):
        run.influence(model, x, test, yt, after, stats)


def test_verify_replay():
    row = dict(task="abc", cpu=1.1, curve_cpu=[.5]*6, peak_mib=512, contrast=dict(five_loss=.5))
    run.replay([row], [dict(row, cpu=2., curve_cpu=[1.]*6, peak_mib=633)])
    with pytest.raises(ValueError, match="Replay mismatch"):
        run.replay([row], [dict(row, contrast=dict(five_loss=.50000000000001))])


def test_synthetic_measurement_and_tables(example, monkeypatch):
    base, _, paired, _, _, x, test, yt = example
    y = (x[:, 0]*x[:, 2]+x[:, 1]+np.random.default_rng(591).normal(size=len(x)) > 0).astype(int)
    tr, val = np.arange(56, len(x)), np.arange(56)
    meta = dict(n_inner=len(tr), n_train=len(x), n_test=len(test), features=x.shape[1])
    monkeypatch.setattr(run.large, "identity", lambda *args: meta)
    monkeypatch.setattr(run.race, "inputs", lambda *args: (x, y, test, yt, tr, val))
    monkeypatch.setattr(run, "AdaptiveTableBoost", lambda **kw: type(base)(**base.get_params()))
    row = run.measure("toy", meta, "stamp", 3)
    row["cpu"] = max(1., row["cpu"])
    settings = dict(order=["toy"], data={"toy": meta}, model=base.get_params())
    paired = deepcopy(paired).fit(x, y, validation_indices=val)
    shared = run.digest(*(paired.validation_curves_[i] for i in run.KEEP))
    refs = {("toy", name): dict(row, unchanged=shared) for name in ("paired", "racing", *run.LIBS)}
    tables = run.tables([row], settings, "stamp", refs)
    assert len(tables["tasks"]) == 6 and len(tables["paths"]) == 6
    assert tables["memory"].trace_mib[0] == 8*6*56*7/run.MIB
    assert (tables["means"].ties == 1).all()
    for bad in (dict(unchanged="1"*64), dict(trace_bytes=0), dict(workers=5)):
        with pytest.raises(ValueError, match="Invalid record"):
            run.tables([dict(row, **bad)], settings, "stamp", refs)
