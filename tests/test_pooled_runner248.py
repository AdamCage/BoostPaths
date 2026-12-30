"""End-to-end guards for experimental claims and archived predictions."""
import copy
import json
import os

import numpy as np
import pytest

from boostpaths.pooled_paths import PooledBoost
from research.pooled248 import data,search,ledger as l,records,audit,tables


@pytest.fixture(scope="module")
def toy():
    g = np.random.default_rng(42)
    x = g.normal(size=(500,7))
    y = ((x[:,0]>0)^(x[:,1]>0)^(x[:,3]>.9)^(g.random(len(x))<.1)).astype(int)
    ix = [np.arange(300),np.arange(300,400),np.arange(400,500)]
    groups = [(x[i],y[i]) for i in ix]
    info = data.prepare("toy",0,(x,y,*ix))
    info["groups_x"] = [0,1,2,3,4,0,4]
    grid = search.parameters("joint",300)
    doc = {"meta":{"toy":[info]},"grid":{"toy":[{"joint":grid}]}}
    key = ("toy",0,"joint")
    row = json.loads(l.encode(search.fit(key,grid,*groups[:2])[0]))
    l.validate(row,doc)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data,"part",lambda t,j,z,d:groups[z])
        fit = json.loads(l.encode(audit.evaluate(key,grid,info,row)))
        records.validate(fit,doc,{key:row})
    return key,doc,row,fit


@pytest.mark.parametrize("target",["decisions","coefficients","cut","choice","top","price",
                                  "nesting","design","test","forest","shared","rebuild"])
def test_damage_detected(toy,target):
    key,doc,row,fit = copy.deepcopy(toy)
    game = fit["display"]["first"]
    if target=="decisions":
        del row["decisions"]["mean"]
    elif target=="coefficients":
        row["decisions"]["best"] = "0"*64
    elif target=="cut":
        row["paths"][1]["rounds"] += 1
    elif target=="choice":
        row["best"] = (row["best"]+1)%3
    elif target=="top":
        game["signed"] = 97
    elif target=="price":
        fit["structure"][0]["excess"] += 1.e8
    elif target=="nesting":
        game.update(free10=2,fixed10=1)
    elif target=="design":
        game["design"] = "0"
    elif target=="test":
        fit["scores"]["first"]["loss"] = -1.
    elif target=="forest":
        fit["structure"][0]["nodes"] = 10**9
    elif target=="shared":
        fit["structure"][0]["shared"] += 1
    elif target=="rebuild":
        fit["valid"] = "0"*64
    with pytest.raises(ValueError):
        l.validate(row,doc)
        records.validate(fit,doc,{key:row})


def test_results_at_source_level():
    if not l.FITS.exists():
        pytest.skip("No archive")
    rows = tables.tables()
    assert len(rows["panel"])==1458 and len(rows["sources"])==486
    assert len(rows["trials"])==1242
    for p in rows["paired"]:
        assert p["wins"]+p["losses"]+p["ties"]==18
        assert (p["holm"] is not None)==(p["rep"]=="all" and p["group"]!="challenge")
    assert len(tables.interactive())==18
    assert tables.verify()==12
    main = [p for p in rows["paired"] if p["rep"]=="all" and p["group"]=="primary"]
    for row in main:
        diffs = []
        for t in tables.interactive():
            def loss(m):
                group = [r["loss"] for r in rows["panel"] if r["model"]==m and
                         r["rule"]=="first" and r["task"]==t]
                return sum(group)/3.
            diffs.append(loss("joint")-loss(row["rival"]))
        assert sum(diffs)/18==pytest.approx(row["delta"])
        assert sum(v< -1.e-12 for v in diffs)==row["wins"]


@pytest.mark.skipif(os.getenv("BOOSTPATHS_248_AUDIT")!="1",reason="Needs local arrays")
@pytest.mark.parametrize("task",["brandpick","thaivideo","smlhouse"])
def test_estimator_reproduces_registered_model(task):
    doc,rows,fits = records.verify()
    k = (task,0,"joint")
    source = doc["meta"][task][0]
    train,valid,test = [data.part(task,0,j,source) for j in range(3)]
    clf = PooledBoost().fit(*train,eval_set=valid)
    assert clf.get_params()==doc["grid"][task][0]["joint"][0]
    assert l.path_hash(clf.validation_curve_.tolist())==rows[k]["paths"][0]["hash"]
    assert audit.structure("joint",clf)==fits[k]["structure"][0]
    assert data.digest(clf.decision_function(test[0]))==fits[k]["scores"]["first"]["digest"]
    assert data.digest(clf.decision_function(valid[0]))==rows[k]["decisions"]["first"]
    assert np.max(np.abs(clf.predict_proba(test[0]).sum(1)-1))<1.e-12
