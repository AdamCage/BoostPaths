"""Negative contracts independent of the private role store."""
import copy
from graphlib import CycleError
import hashlib
import json

import numpy as np
import pytest

from research.consolidation import data,engine,score,registry
from research.consolidation.adapters import Encoder,split_valid


def test_history_contracts():
    a=registry.get_records()
    registry.validate(a)
    for broken in (a[:-1], a+[a[0]], [{**a[0],"refs":["research/missing.md:1"]}]+a[1:]):
        with pytest.raises(ValueError):
            registry.validate(broken)
    first,second=copy.deepcopy(a[:2])
    first["links"]=[["inherits","002"]]
    second["links"]=[["inherits","001"]]
    with pytest.raises(CycleError):
        registry.validate([first,second]+a[2:])


def test_refuse_early_access(tmp_path,monkeypatch):
    monkeypatch.setattr(data,"LOCAL",tmp_path)
    with pytest.raises(PermissionError):
        data.read({},"truth")
    a=np.arange(360.).reshape(-1,3)
    y=(np.arange(120)%2).astype(int)
    info=data.save_roles("smoke","test",0,a,y,[],np.arange(120),np.split(np.arange(120),3))
    assert "y" not in data.read(info,"query")
    q=tmp_path/"smoke/query/test-0.npz"
    q.write_bytes(q.read_bytes()+b"changed")
    with pytest.raises(ValueError,match="Input"):
        data.read(info,"query")
    np.savez(q,x=a,y=y)
    info["files"]["query"]=data.sha(q)
    with pytest.raises(PermissionError):
        data.read(info,"query")


def test_groups_and_chronology():
    with pytest.raises(ValueError,match="overlap"):
        data.safe_roles([[1,2],[3,4],[1,5]])
    with pytest.raises(ValueError,match="Future"):
        data.safe_roles([[1,2],[3],[5]],[[2,4],[3],[5]])
    with pytest.raises(ValueError):
        split_valid(dict(time=np.ones(10)),1)
    a=np.array([9,7,9,10,7,8])
    stop,cal=split_valid(dict(time=a),1)
    assert a[stop].max()<a[cal].min()
    stop,cal=split_valid(dict(g=a),1)
    assert not set(a[stop]).intersection(a[cal])


def test_encoder_contamination():
    x=np.array([[1.,2.],[1.,np.nan],[3.,8.]])
    m=Encoder().fit(x,[0])
    q=np.array([[9.,np.nan],[1.,11.]])
    np.testing.assert_array_equal(m.transform(q),[[0.,5.],[1.,11.]])
    np.testing.assert_array_equal(m.transform(x),[[1.,2.],[1.,5.],[2.,8.]])
    assert np.isnan(m.transform(q,native=True)[0,1])
    with pytest.raises(ValueError):
        m.transform(q[:,:1])


def test_frozen_receipt_and_dropped_loser(tmp_path):
    j=dict(key="trial",profiles=[[10,4,0],[20,5,1]],modes=["budget"])
    l=dict(job=j,attempts=[dict(k=i,profile=p,status="ok") for i,p in enumerate(j["profiles"])],
           decisions={"budget":{"chosen":[0]}})
    file=tmp_path/"lock.json"
    engine.save(file,l)
    r=dict(key="trial",lock=data.sha(file),outputs={"budget":{"sha256":"none"}})
    score.assert_coverage([j],[l],[r])
    corrupt=copy.deepcopy(l)
    corrupt["attempts"].pop()
    with pytest.raises(ValueError,match="Omitted"):
        score.assert_coverage([j],[corrupt],[r])
    with pytest.raises(ValueError,match="Sealed"):
        engine.save(file,corrupt)
    corrupt=copy.deepcopy(l)
    corrupt["decisions"]["budget"]["chosen"]=[1]
    with pytest.raises(ValueError,match="Changed validation"):
        score.assert_coverage([j],[corrupt],[r])
    with pytest.raises(ValueError,match="incomplete"):
        score.assert_coverage([j],[l],[])


def test_no_truth_before_manifest(monkeypatch,tmp_path):
    monkeypatch.setattr(score,"OUT",tmp_path)
    def reject(*args):
        pytest.fail("Opened test labels before completing coverage")
    monkeypatch.setattr(score,"load_truth",reject)
    engine.save(tmp_path/"D.freeze.json",dict(jobs=[dict(key="a")]))
    engine.save(tmp_path/"D.predictions.json",[])
    (tmp_path/"D.locks.jsonl").write_text("")
    with pytest.raises(ValueError,match="incomplete"):
        score.score("D")


def test_resume_and_model_cache(monkeypatch,tmp_path):
    monkeypatch.setattr(data,"LOCAL",tmp_path)
    monkeypatch.setattr(engine,"LOCAL",tmp_path)
    a=np.arange(360.).reshape(-1,3)
    y=(np.arange(120)%2).astype(int)
    info=data.save_roles("smoke","test",0,a,y,[],np.arange(120),np.split(np.arange(120),3))
    job=next(j for j in engine.expected("smoke",[info],"test") if j["method"]=="constant")
    assert engine.execute(job,info,"fit")=="fitted"
    assert engine.execute(job,info,"predict")=="done"
    assert engine.execute(job,info,"full")=="cached"
    assert engine.execute(job,info,"replay")=="replayed"
    out=engine.folder(job)/"budget.npy"
    out.write_bytes(out.read_bytes()[::-1])
    with pytest.raises(ValueError,match="cache"):
        engine.execute(job,info,"full")


def test_stable_metrics():
    r=score.metrics(np.ones(9,dtype=int),np.full(9,-1e6))
    assert np.isclose(r["loss"],-np.log(1.e-15))
    assert r["auc"] is None and r["ap"] is None
    with pytest.raises(ValueError):
        score.metrics(np.array([1]),np.array([np.nan]))
