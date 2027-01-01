"""Synthetic-only tests for the controlled 252/254 comparison."""
import json

import numpy as np
import pytest

pytest.importorskip("numba")
from research.consolidation import interactions as ix


@pytest.fixture
def example():
    rng = np.random.default_rng(413)
    x = rng.normal(size=(356, 5))
    y = (x[:,0]*x[:,1]+.3*rng.normal(size=len(x)) > .2).astype(int)
    x[::17, 3] = np.nan
    data = dict(x=x, y=y, g=np.arange(len(x)))
    def subset(a,b):
        return {k:v[a:b] for k,v in data.items()}
    return subset(0,224), subset(224,324), dict(x=x[324:])


@pytest.fixture
def sealed(tmp_path, monkeypatch, example):
    for name in ("PLAN","LOCK","LEDGER","HOME","MANIFEST","SYNTH"):
        monkeypatch.setattr(ix,name,tmp_path/name)
    meta = dict(task="example",fold=0,family="toy",n=[224,100,32],p=5,temporal=False,cats=[])
    monkeypatch.setattr(ix,"jobs",lambda:[meta])
    monkeypatch.setattr(ix,"plan",lambda:dict(jobs=[meta],methods=ix.METHODS,
                                              simulations=ix.LAWS,seeds=[25401]))
    def read(record,role):
        assert record == meta
        if role=="query":
            assert ix.LOCK.exists()
        return dict(zip(("train","valid","query"),example))[role]
    original = ix.estimate
    def fit(*args,rounds=4,patience=2):
        return original(*args,rounds=rounds,patience=patience)
    monkeypatch.setattr(ix,"estimate",fit)
    monkeypatch.setattr(ix.data,"read",read)
    frozen = ix.publish(ix.PLAN,ix.encode(ix.plan()))
    return meta, frozen


def test_components_groups_and_time(example):
    train = example[0]
    x,g=train["x"],train["g"]
    g[1] = g[0]
    x[2] = x[1]
    x[3] = x[0]
    x[3,0] += 1e-13
    ids=ix.components(x,g)
    assert len(set(ids[:4])) == 1
    assert ix.eligibility(np.column_stack([x,np.ones(len(x)),g%10])).tolist()==[True]*5+[False]*2
    for use_time in (False,True):
        if use_time:
            train["time"]=g//30
            x[100]=x[0]
            ids=ix.components(x,g)
        parts=list(ix.folds(train,9))
        assert len(parts)==3
        for a,b in parts:
            assert len(a)<=512 and len(b)<=256
            assert not set(ids[a]).intersection(ids[b])
            if use_time:
                assert max(train["time"][a]) < min(train["time"][b])
        if not use_time:
            assert sorted(np.concatenate([b for a,b in parts]))==list(range(len(x)))
    train["time"]=g%3
    with pytest.raises(ValueError,match="Four periods"):
        list(ix.folds(train,9))


def test_historical_local_parity(example):
    train,valid,query=example
    name="local-4"
    baseline=ix.adapters.fit_one(name,dict(cats=[]),train,valid,4,2,ix.SEED,common=True)
    obj,info=ix.estimate(train,valid,name,ix.SEED,4,2)
    assert info["selection"] is None
    assert info["stop_rows"]+info["calibration_rows"] == len(valid["x"])
    assert obj["model"].best_iteration==baseline.model.best_iteration
    np.testing.assert_equal(obj["model"].trees_,baseline.model.trees_)
    np.testing.assert_allclose(ix.forecast(obj,query["x"]),baseline.predict(query["x"]),
                               atol=1e-12,rtol=0.)


def test_ratio_identity_and_nonlinear_witness():
    x=np.array([[.4,2.],[.6,1.],[-.2,1.]])
    assert ix.ratio_identity(x,.2)==0
    for bad in (0.,-1.,np.nan):
        x[0,1]=bad
        with pytest.raises(ValueError,match="positive"):
            ix.ratio_identity(x,.2)
    for law in ix.LAWS:
        row=ix.geometry(law,25401)
        assert np.isfinite([row[k] for k in ("formula","axis","linear_grid")]).all()
        if law=="ros":
            assert row["oblique"]==row["formula"]
            assert row["mismatch"]==row["shift_mismatch"]==0
        else:
            assert row["segment"]==[True,True,False]


def test_fallback(sealed,example,monkeypatch):
    meta,frozen=sealed
    def fail(*args):
        raise ArithmeticError("controlled failure")
    monkeypatch.setattr(ix,"estimate",fail)
    train,valid,query=example
    row=ix.train_one(meta,train,valid,"cycle252",0,frozen)
    assert row["status"]=="ArithmeticError"
    y=train["y"]
    assert row["decision"]["fallback"]==pytest.approx(np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
    assert ix.record(meta,"cycle252",frozen)==row
    with pytest.raises(PermissionError):
        ix.predict_one(meta,row,dict(x=query["x"],y=[]))


def test_full_path(sealed,example):
    for name in ix.adapters.RIVALS:
        pytest.importorskip(name)
    meta,frozen=sealed
    ix.warm()
    ix.train_fold(meta,frozen)
    table=ix.lock(frozen)
    assert len(table["records"])==len(ix.METHODS)==14
    assert all(r["status"]=="ok" for r in table["records"])
    fe=[r for r in table["records"] if r["method"].endswith("-FE")]
    assert len(fe)==4
    assert len({ix.digest(r["decision"]["selection"]) for r in fe})==1
    assert len(fe[0]["decision"]["selection"]["keys"])==24
    ix.train_fold(meta,frozen)
    assert ix.lock(frozen)==table
    with pytest.raises(FileNotFoundError):
        ix.predict_all(frozen)
    ix.publish(ix.LOCK,ix.encode(table))
    ix.publish(ix.SYNTH,b"".join(ix.encode(ix.geometry(law,25401)) for law in ix.LAWS))
    blob=ix.predict_all(frozen)
    assert blob==ix.predict_all(frozen)
    for line in blob.splitlines():
        row=json.loads(line)
        logits=np.load(ix.HOME/row["filename"],allow_pickle=False)
        assert logits.dtype==np.float64 and logits.shape==(32,)
        assert np.isfinite(logits).all() and row["p95"]>=0.
    ix.publish(ix.LEDGER,blob)
    ix.publish(ix.MANIFEST,ix.encode({p.name:ix.data.sha(p)
                                      for p in (ix.PLAN,ix.LOCK,ix.SYNTH,ix.LEDGER)}))
    ix.verify(replay=True)
    (ix.HOME/row["filename"]).write_bytes(b"bad")
    with pytest.raises(ValueError,match="cache mismatch"):
        ix.verify(replay=True)
    ix.LEDGER.write_bytes(blob+blob)
    with pytest.raises(ValueError,match="manifest changed"):
        ix.verify()
