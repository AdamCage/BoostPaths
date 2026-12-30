"""Audit the training API separately from the study driver."""
import copy
import os

import numpy as np
import pytest

from boostpaths.angle_paths import AngleBoost
from research.angle245 import decisions as d, audit, tables, run
from research.angle245.check_search import KEYS


def test_seven_searches_separate_residual_and_additional_year_controls():
    old,exact = d.previous()
    new = {k:dict(ns=3,trial=dict(loss=0 if k[-1] in "CD" else .6,
                                  rounds=7,curve_hash="a"*64))
           for block in KEYS.values() for k in block}
    pool,available = d.merge(old,new)
    picks = d.choices(pool)
    assert len(picks)==198
    for (t,s,m),pick in picks.items():
        if m not in d.LIBS:
            assert pick["key"][-1] in "ABE"
            assert pick["slots"]==list("E" if m=="residual" else "ABE")
        if m in d.BRANCH:
            assert pick["key"][-1]==("E" if m=="residual" else "A")
        if m in d.LIBS and (t,s) in d.CASES:
            assert tuple(pick["key"]) in available
            assert pick["search_ns"]==sum(old[t,s,m]["cpu"]["search_ns"])
        if (t,s) in d.NEW:
            assert pick["search_ns"]==3*len(pick["slots"])
    jobs = d.required(picks)
    assert len(set(jobs))==len(jobs)
    assert len([k for k in jobs if k[3] in "CD"])==8
    for k,r in available.items():
        row = audit.shared(k,r,exact[k[:3]])
        audit.validate(k,row,r["meta"],pool[k]["trial"])


@pytest.mark.parametrize("mode",d.OWN)
def test_job_and_attribution_invariants_without_external_data(monkeypatch,mode):
    rng = np.random.default_rng(245042)
    x = rng.normal(size=(1250,7))
    y = (x[:,0]*x[:,1]+.3*x[:,2]>0).astype(np.int64)
    pack = x[:1100],y[:1100],x[1100:],y[1100:],np.arange(900),np.arange(900,1100),np.arange(7)
    key = "video",245011,mode,"E"
    trial = dict(params=run.c.settings(mode,"E"),rounds=4)
    meta = dict(features=7,n_train=1100,n_test=150,test_positive=int(y[1100:].sum()),groups=7)
    monkeypatch.setattr(run,"inputs",lambda:({key:dict(trial=trial)},{key[:2]:meta}))
    monkeypatch.setattr(run.fresh,"registered",lambda t,s:pack)
    monkeypatch.setattr(run.branch,"warm",lambda:None)
    r,loss = run.job(key)
    assert len(loss)==150 and loss.mean()==r["scores"]["logloss"]
    run.validate(key,r)
    for obj,field in (("game","hash"),("tree","structure_hash"),("scores","pred_hash")):
        edited = copy.deepcopy(r)
        edited[obj][field] = "invalid"
        with pytest.raises(ValueError):
            run.validate(key,edited)
    r["tree"]["stats"]["continued"] = 99999
    with pytest.raises(ValueError):
        run.validate(key,r)


def test_effect_signs_and_equal_task_weighting():
    effects = tables.effects("t",2,"m","test",dict(B=5.,C=4.,D=2.,E=1.5))
    assert effects["interaction"]==.5
    assert effects["rate_l2_6"]==-2.5
    assert effects["l2_slow"]==-.5
    rows = [dict(task=t,model="x",loss=k,error=1.e-9,rounds=1)
            for k,t in enumerate(("sgemm","year","year","cook","cook","cook"))]
    r, = tables.reduce_by_task(rows,["loss"],["main"],["x"])
    assert r["loss"]==pytest.approx((0+1.5+4)/3)


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_245_AUDIT")!="1",reason="Requires full local datasets")
@pytest.mark.parametrize("key",[("cook",243011),("jannis",239011),*d.NEW])
def test_wrapped_api_matches_archived_search_and_full_fit(key):
    t,s = key
    pool,_ = run.inputs()
    if key in d.NEW:
        pack = run.fresh.registered(t,s)
    else:
        pack,_ = run.c.search.inputs(t,s)
    x,y,test,yt,tr,va,_ = pack
    model = AngleBoost().fit(x,y,validation_indices=va)
    choice = d.choices(pool)[t,s,"angle"]
    assert choice["key"][-1]=="ABE"[model.choice_]
    assert choice["rounds"]==model.n_estimators_
    for slot,curve in zip("ABE",model.validation_curves_,strict=True):
        np.testing.assert_array_equal(curve,pool[t,s,"angle",slot]["trial"]["curve"])
    wanted = run.c.by_key(d.FITS)[tuple(choice["key"])]
    assert run.structure(model.model_)==wanted["tree"]
    score = run.c.old.metrics(model.decision_function(test),yt)
    assert all(wanted["scores"][name]==val for name,val in score.items())
