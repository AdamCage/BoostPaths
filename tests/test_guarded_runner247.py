"""Protocol tests with fabricated data, plus a gated public-estimator replication."""
import copy
import json
import os

import numpy as np
import pytest

from boostpaths.guarded_paths import GuardBoost
from research.guarded247 import data,search,ledger as l,records,audit,tables


@pytest.fixture(scope="module")
def toy():
    g = np.random.default_rng(42)
    x = g.normal(size=(500,7))
    y = ((x[:,0]>0)^(x[:,1]>0)^(x[:,3]>.9)^(g.random(len(x))<.1)).astype(int)
    ix = [np.arange(300),np.arange(300,400),np.arange(400,500)]
    groups = [(x[i],y[i]) for i in ix]
    info = data.prepare("toy",0,(x,y,*ix))
    info["groups_x"] = [0,1,2,3,4,0,4]
    grid = search.parameters("flat",300)
    doc = {"meta":{"toy":[info]},"grid":{"toy":[{"flat":grid}]}}
    key = ("toy",0,"flat")
    row = json.loads(l.encode(search.fit(key,grid,*groups[:2])[0]))
    l.validate(row,doc)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data,"part",lambda t,j,z,d:groups[z])
        fit = json.loads(l.encode(audit.evaluate(key,grid,info,row)))
        records.validate(fit,doc,{key:row})
    return key,doc,row,fit


@pytest.mark.parametrize("target",["decisions","coefficients","cut","budget","top","interval",
                                  "nesting","design","test","forest","shapley","rebuild"])
def test_damage_detected(toy,target):
    key,doc,row,fit = copy.deepcopy(toy)
    game = fit["display"]["guard"]
    pool = row["pools"]["guard"]
    if target=="decisions":
        del row["pools"]["mean"]
    elif target=="coefficients":
        pool["weights"][0] += .2
    elif target=="cut":
        row["paths"][1]["rounds"] += 1
    elif target=="budget":
        row["k"] += 1
    elif target=="top":
        game["signed"] = 97
    elif target=="interval":
        fit["joint"]["free"][0]["hi"] = -1.e6
    elif target=="nesting":
        game.update(free10=2,fixed10=1)
    elif target=="design":
        game["design"] = "0"
    elif target=="test":
        fit["scores"]["first"]["loss"] = -1.
    elif target=="forest":
        fit["topology"]["first"]["nodes"] = 10**9
    elif target=="shapley":
        fit["attribution"] = .001
    elif target=="rebuild":
        fit["valid"] = "0"*64
    with pytest.raises(ValueError):
        l.validate(row,doc)
        records.validate(fit,doc,{key:row})


def test_game_slack():
    g = np.tile([5.,-4.,3.+1.e-11,-3.],(8,3,1))
    assert audit.retention(g,None,0.,False)==0
    g[:,:,2] += 1.e-8
    assert audit.retention(g,None,0.,False)==3


def test_comparison_counts_ties_and_disjoint_families():
    data = tables.comparison("test",[0,0,0,0],[1,1,1,1.e-13])
    assert (data["wins"],data["ties"],data["losses"],data["p"])==(3,1,0,.25)
    assert tables.holm({0:.02,1:.019,2:.3})==pytest.approx({0:.057,1:.057,2:.3})
    assert [len(g[2]) for g in tables.FOCUS[:2]]==[3,8]


def test_results_at_source_level():
    if not l.FITS.exists():
        pytest.skip("No archive")
    rows = tables.tables()
    assert len(rows["panel"])==2880 and len(rows["sources"])==960
    assert len(rows["joint"])==3*576
    for p in rows["paired"]:
        assert p["wins"]+p["losses"]+p["ties"]==24
        assert (p["holm"] is not None)==(p["rep"]=="all" and p["group"] in ("primary","secondary"))
    assert len(tables.interactive())==24
    assert tables.verify()==11


@pytest.mark.skipif(os.getenv("BOOSTPATHS_247_AUDIT")!="1",reason="Needs local arrays")
@pytest.mark.parametrize("task",["optima","anuran","beantrade"])
def test_estimator_reproduces_registered_model(task):
    doc,rows,fits = records.verify()
    k = (task,0,"flat")
    source = doc["meta"][task][0]
    (x,y),(a,b),(z,t) = [data.part(task,0,j,source) for j in range(3)]
    clf = GuardBoost().fit(np.vstack([x,a]),np.r_[y,b],
                           validation_indices=np.arange(len(x),len(x)+len(a)))
    p = rows[k]["pools"]["guard"]
    assert clf.weights_.tolist()==p["weights"]
    assert clf.pairs_==rows[k]["k"]
    for curve,info in zip(clf.validation_curves_,rows[k]["paths"],strict=True):
        assert l.path_hash(curve.tolist())==info["hash"]
    assert audit.structure(clf.model_)==fits[k]["topology"]["guard"]
    score = clf.decision_function(z)
    for name,value in audit.score(t,score).items():
        if name!="digest":
            assert value==pytest.approx(fits[k]["scores"]["guard"][name],abs=1.e-11)
    assert audit.score(b,clf.decision_function(a))["loss"]==pytest.approx(clf.validation_loss_,abs=1.e-11)
    assert np.max(np.abs(clf.predict_proba(z).sum(1)-1))<1.e-12
