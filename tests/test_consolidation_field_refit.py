"""Paired, synthetic checks for fixed/retrained changes in 238 and 255."""
import json

import numpy as np
import pytest

pytest.importorskip("numba")
from research.consolidation import field_refit as study


@pytest.fixture
def sample():
    rng=np.random.default_rng(2781)
    x=rng.normal(size=(416,8))
    y=(x[:,0]+x[:,1]*x[:,2]+rng.normal(size=len(x))>.5).astype(int)
    g=np.arange(len(y))
    def part(a,b):
        return dict(x=x[a:b],y=y[a:b],g=g[a:b])
    return part(0,288),part(288,384),dict(x=x[384:])


def test_refinement_first_step_and_later_address_lock(sample):
    x,y=sample[0]["x"],sample[0]["y"]
    for n in (1,9):
        results={}
        for m in study.LEAVES:
            paths,logs=study.fit_leaves(x,y,m,42,n)
            results[m]=(paths,study.leaves_report(x,paths,logs))
        assert results["axis238"][1]["structure"]==results["frozen238"][1]["structure"]
        for i in range(2):
            frozen=results["frozen238"][0][i][3]
            shrink=results["shrink238"][0][i][3]
            axis=results["axis238"][0][i][3]
            np.testing.assert_array_equal(shrink[0].values,frozen[0].values)
            assert not np.array_equal(frozen[0].values,axis[0].values)
            for original,replayed in zip(axis,frozen,strict=True):
                for key in ("nodes","routes","coords","fanout"):
                    np.testing.assert_array_equal(getattr(original,key),getattr(replayed,key))
        if n==1:
            assert results["shrink238"][1]==results["frozen238"][1]


def test_energy_native_profile_and_fixed_history(sample):
    x,y=sample[0]["x"],sample[0]["y"]
    fits={k:study.fit_energy(x,y,k,42,10) for k in study.ENERGY}
    records={k:study.energy_report(v,k) for k,v in fits.items()}
    for key in study.ENERGY:
        assert records[key]["error"]<1e-7
    fresh,frozen,energy=(fits[k] for k in ("fresh255","frozen255","energy255"))
    np.testing.assert_array_equal(fresh.rules_,frozen.rules_)
    np.testing.assert_array_equal(fresh.values_[:,0],frozen.values_[:,0])
    np.testing.assert_array_equal(fresh.levels_[0,0],energy.levels_[0,0])
    np.testing.assert_allclose(frozen.levels_[0,0],energy.levels_[0,0],atol=1e-10)
    assert not np.array_equal(fresh.values_,frozen.values_)
    assert records["off255"]["charge"]==0.
    assert records["fee255"]["multiplier"]==1.
    assert records["frozen255"]["multiplier"]>records["fresh255"]["multiplier"]
    for name in ("fresh255","energy255"):
        repeated,_,_=study.rescale(fits[name],name=="energy255")
        np.testing.assert_allclose(repeated,fits[name].values_,atol=1e-10,rtol=0.)


def test_constant_fields_empty_levels(sample):
    x,y=sample[0]["x"]*0,sample[0]["y"]
    for m in study.ENERGY:
        model=study.fit_energy(x,y,m,7,3)
        details=study.energy_report(model,m)
        assert not details["splits"] and details["multiplier"] is None
        np.testing.assert_allclose(model.decision_function(x),model.intercept_,atol=1e-12)


def test_fixed_geometry_guard():
    rows={name:dict(status="ok",detail=dict(structure="a")) for name in study.METHODS}
    study.check_structure(rows)
    rows["frozen238"]["detail"]["structure"]="b"
    with pytest.raises(ValueError,match="geometry"):
        study.check_structure(rows)


def test_complete_synthetic_run(tmp_path,monkeypatch,sample):
    meta=dict(panel="D",family="toy",task="synthetic",fold=0,cats=[],temporal=False,n=[288,96,32])
    monkeypatch.setattr(study,"ROUNDS",4)
    for name in ("PLAN","LOCK","MANIFEST","LEDGER","HOME"):
        monkeypatch.setattr(study,name,tmp_path/name)
    monkeypatch.setattr(study,"jobs",lambda:[meta])
    monkeypatch.setattr(study,"plan",lambda:dict(jobs=[dict(meta,inputs=study.digest(meta))],
                                                methods=study.METHODS))
    def read(record,role):
        assert record==meta
        assert role in ("train","valid") or (role=="query" and study.LOCK.exists())
        return dict(zip(("train","valid","query"),sample,strict=True))[role]
    monkeypatch.setattr(study.data,"read",read)
    study.warm()
    frozen=study.publish(study.PLAN,study.encode(study.plan()))
    train,valid,query=sample
    train["x"][::13,-1]=np.nan
    first=study.train_one(meta,train,valid,"off255",0,frozen)
    with pytest.raises(FileNotFoundError):
        study.lock(frozen)
    with pytest.raises(PermissionError):
        study.predict_one(meta,first,dict(x=query["x"],y=[]))
    with pytest.raises(ValueError,match="Numeric D"):
        study.train_fold(dict(meta,cats=[1]),frozen)
    study.train_fold(meta,frozen)
    rows=study.lock(study.fixed())
    assert first==study.record(meta,"off255",frozen)
    assert all(r["status"]=="ok" for r in rows["records"])
    study.publish(study.LOCK,study.encode(rows))
    predictions=study.predict_all(frozen)
    assert predictions==study.predict_all(frozen)
    assert len(predictions.splitlines())==len(study.METHODS)==9
    for line in predictions.splitlines():
        p=json.loads(line)
        logits=np.load(study.HOME/p["filename"],allow_pickle=False)
        assert logits.shape==(32,) and logits.dtype==np.float64 and np.isfinite(logits).all()
    study.publish(study.LEDGER,predictions)
    study.publish(study.MANIFEST,study.encode({p.name:study.data.sha(p)
                                         for p in (study.PLAN,study.LOCK,study.LEDGER)}))
    study.verify(replay=True)
    (study.HOME/p["filename"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="cache"):
        study.verify(replay=True)
    study.LEDGER.write_bytes(predictions+predictions)
    with pytest.raises(ValueError,match="manifest"):
        study.verify()
