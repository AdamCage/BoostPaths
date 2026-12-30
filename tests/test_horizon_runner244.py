"""Both registries, validation decisions and the final inference interface."""
from copy import deepcopy
import json
import os

import numpy as np
import pytest

from boostpaths.horizon_paths import AdaptiveCanopyBoost
from research.horizon244 import run, search, tables
from research.horizon244.search import old


def test_short_curve_prefix_and_patience():
    p = old.CanopyBoost(max_depth=6,mode="axis").get_params()
    base = dict(params=p,curve=[.6]*384)
    base["curve"] = [.8-.0001*i for i in range(384)]
    key = "test",10,"axis",0
    q = search.extend(key[2],p)
    assert p["n_estimators"]==384 and q["n_estimators"]==1536
    new = old.race._trial(q,base["curve"]+[.75]*51,1536)
    search.check(dict(key=list(key),ns=7,trial=new),key,base)
    for curve in (base["curve"]+[.75]*50,base["curve"]+[.75]*52,[.9]+new["curve"][1:]):
        bad = old.race._trial(q,curve,1536)
        with pytest.raises(ValueError):
            search.check(dict(key=list(key),ns=7,trial=bad),key,base)


def test_all_sealed_decisions_and_archived_selections():
    assert search.verify_stamp()==run.signature()["search"]
    assert run.STAMP.read_bytes()==search.source.encode(run.signature())
    records = search.inner(search.verify_stamp())
    assert len(records)==293 and search.choose(records)==search.PICKS.read_bytes()
    chosen = run.fits(records)
    assert len(chosen)==112 and sum(item[0]["rounds"][0]>384 for item in chosen.values())==36
    for t,s in old.CASES:
        trials = {m:chosen[t,s,m][0]["trials"] for m in old.MODES}
        mode,index = run.select_pair(trials)
        expected = min((v["loss"],j,i) for j,m in enumerate(("canopy","free"))
                       for i,v in enumerate(trials[m]))
        assert (("canopy","free")[expected[1]],expected[2])==(mode,index)


def test_replay_drops_only_timers():
    pair = [dict(task="t",seed=1,model="x",pred_hash="A",cpu=dict(full_ns=21)),
            dict(task="t",seed=1,model="x",fixed=dict(stable=[4]))]
    changed = deepcopy(pair)
    changed[0]["cpu"]["full_ns"] = 100
    run.replay_check(changed,pair)
    changed[0]["pred_hash"] = "BAD"
    with pytest.raises(ValueError):
        run.replay_check(changed,pair)
    changed[0]["pred_hash"] = "A"
    changed[1]["fixed"]["stable"][0] = 2
    with pytest.raises(ValueError):
        run.replay_check(changed,pair)


def test_synthetic_matched_games():
    rng = np.random.default_rng(128)
    x = rng.normal(size=(810,9))
    y = (x[:,1]*x[:,2]+rng.normal(size=len(x))>.05).astype(float)
    pack = (x[:700],y[:700],x[700:],y[700:],np.arange(510),np.arange(510,700),np.arange(9))
    rows = search.load_rows(search.PREVIOUS)
    for name in old.ALL:
        key = "cook",243029,name
        trials = rows[key]["details"]["trials"]
        for trial in trials:
            trial["rounds"] = 8
        est,native,_ = run.refit(name,*pack[:2],run.details_for(key,trials))
        scores,_ = old.scores(est,pack,"cook",name in old.MODES)
        game = run.panel.measure(key,est,native,pack,scores["attribution"])
        r = dict(task=key[0],seed=key[1],model=name,meta=dict(groups=9),**scores)
        tables.validate_game(r,game)
        assert game["fixed"]["capped"]+1.e-9>=game["moving"]["capped"]
        wrong = deepcopy(game)
        wrong["half_hits"] = 97
        with pytest.raises(ValueError):
            tables.validate_game(r,wrong)


def test_table_data_integrity():
    records = search.load_rows(search.JOURNAL)
    exact = search.load_rows(run.EXACT)
    for key in old.keys():
        tables.validate_game(records[key],exact[key])
    c = tables.tables()
    assert len(c["summary"])==40 and len(c["folds"])==128
    assert len(c["paths"])==112 and len(c["gates"])==64 and len(c["contrasts"])==40
    assert len(c["budget"])==48 and len(c["stability"])==24
    assert sum(r["extended"] for r in c["paths"])==131
    means = [r for r in c["summary"] if r["task"]=="mean" and r["model"]!="select"]
    assert sum(r["mean_rank7"] for r in means)==pytest.approx(28.)
    assert sum(r["rank7"] for r in means)==pytest.approx(28.)
    for row in c["folds"]:
        if row["model"]!="select":
            continue
        donor = records[row["task"],row["seed"],row["winner"]]
        assert row["choice"]==donor["details"]["indices"][0]+2*(row["winner"]=="free")
        assert row["logloss"]==donor["logloss"]
        assert row["cpu"]>=donor["cpu"]["full_ns"]/1.e9


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_244_AUDIT")!="1",reason="requires source data")
@pytest.mark.parametrize("task,seed",[("cook",243011),("jannis",239011)])
def test_end_to_end_adaptive_fit(task,seed):
    (x,y,test,yt,_,va,_),_ = search.inputs(task,seed)
    est = AdaptiveCanopyBoost().fit(x,y,validation_indices=va)
    records = search.load_rows(search.JOURNAL)
    trials = [t for name in ("canopy","free") for t in records[task,seed,name]["details"]["trials"]]
    for v,tr in zip(est.validation_curves_,trials,strict=True):
        np.testing.assert_array_equal(v,tr["curve"])
    row = tables._member(records,task,seed,"select")
    assert row["model"]==est.mode_ and row["details"]["rounds"]==[est.n_estimators_]
    assert run.structure(est.model_)["structure_hash"]==row["details"]["structure_hash"]
    result = old.metrics(est.decision_function(test),yt)
    assert all(value==row[key] for key,value in result.items())
