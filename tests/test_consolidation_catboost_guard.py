"""No archives or external labels are needed for these CatBoost guard tests."""
import json

import pytest

pytest.importorskip("numba")
pytest.importorskip("catboost")
from research.consolidation import catboost_guard as guard


def test_scope_and_budget():
    m=dict(panel="D",cats=[1],temporal=False,n=[200],groups=[190],units=[200])
    assert guard.eligible(m)
    assert not guard.eligible(dict(m,cats=[]))
    assert not guard.eligible(dict(m,groups=[200]))
    assert guard.eligible(dict(m,groups=[200],temporal=True))
    assert not guard.eligible(dict(m,panel="reserved"))
    job=dict(profiles=[[8,4,0],[8,4,1]],B=5.)
    attempts=[dict(k=i,profile=p,status="ok",validation=1-i,cumulative=3.*(i+1))
              for i,p in enumerate(job["profiles"])]
    locked=dict(job=job,attempts=attempts,decisions=dict(budget=dict(chosen=[0])))
    guard.check_attempts(locked)
    locked["decisions"]["budget"]["chosen"]=[1]
    with pytest.raises(ValueError,match="Budget"):
        guard.check_attempts(locked)


def test_native_and_guard_predictions(tmp_path,monkeypatch):
    eng=guard.eng
    meta,train,valid,q=eng.fixture()
    meta.update(panel="D",n=[200,88,len(q)],groups=[100,44,12],units=[200,88,len(q)])
    job=dict(method="catboost",regime="main",seed=266011,task=meta["task"],fold=0,
             key="test",B=30.,profiles=[[8,4,i] for i in range(6)],modes=["budget"])
    for name in ("PLAN","LOCK","MANIFEST","LEDGER","HOME"):
        monkeypatch.setattr(guard,name,tmp_path/name)
    monkeypatch.setattr(guard,"jobs",lambda:[(job,meta)])
    monkeypatch.setattr(guard,"plan",lambda:dict(jobs=[job],methods=guard.METHODS))
    def read(m,role):
        assert m==meta
        if role=="query":
            assert guard.LOCK.exists()
        return dict(train=train,valid=valid,query=dict(x=q))[role]
    monkeypatch.setattr(guard.data,"read",read)
    monkeypatch.setattr(eng,"read",read)
    native=tmp_path/"baseline"
    monkeypatch.setattr(eng,"folder",lambda job:native)
    frozen=guard.publish(guard.PLAN,guard.encode(guard.plan()))
    original=guard.catboost.CatBoostClassifier.fit
    own=guard.train_one(job,meta,frozen)
    assert original is guard.catboost.CatBoostClassifier.fit
    assert all(a["status"]=="ok" for a in own["attempts"])
    assert any("OneHotFeature" in a["splits"] for a in own["attempts"])
    assert guard.train_one(job,meta,frozen)==own
    guard.publish(guard.LOCK,guard.encode(guard.locked(guard.fixed())))
    with pytest.raises(FileNotFoundError,match="native"):
        guard.predict_all(frozen)
    lock,models=eng.fit_attempts(job,meta,train,valid)
    assert models[0].model.get_all_params()["one_hot_max_size"]==2
    eng.save(native/"lock.json",lock)
    eng.predict_locked(native,meta,models,lock)
    blob=guard.predict_all(frozen)
    guard.publish(guard.LEDGER,blob)
    guard.publish(guard.MANIFEST,guard.encode({p.name:guard.data.sha(p)
                              for p in (guard.PLAN,guard.LOCK,guard.LEDGER)}))
    guard.verify(replay=True)
    records=[json.loads(line) for line in blob.splitlines()]
    assert len(records)==2
    assert (guard.HOME/records[1]["filename"]).read_bytes()==(native/"budget.npy").read_bytes()
    (native/"budget.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="cache"):
        guard.verify(replay=True)
