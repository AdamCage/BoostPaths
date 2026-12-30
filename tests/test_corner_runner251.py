"""Selection, locked records, interpretation and replay audits."""
import copy
import os,json
import numpy as np
import pytest

from research.corner251 import audit,data,ledger as l,search,records,budget


@pytest.fixture(scope="module")
def demo():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500,7))
    y = ((x[:,0]>0)^(x[:,1]>0)^(x[:,3]>.9)^(rng.random(len(x))<.1)).astype(int)
    ix = [np.arange(300),np.arange(300,400),np.arange(400,500)]
    groups = [(x[i],y[i]) for i in ix]
    info = data.prepare("toy",0,(x,y,*ix))
    info["groups_x"] = [0,1,2,3,4,0,4]
    grid = {m:search.parameters(m,300) for m in l.MODES}
    doc = {"meta":{"toy":[info]},"grid":{"toy":[grid]}}
    rows,fits = {},{}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data,"part",lambda t,j,z,d:groups[z])
        for m,g in grid.items():
            k = ("toy",0,m)
            row = json.loads(l.encode(search.job(k,g,info)))
            l.validate(row,doc)
            row["clock"] *= 2
            rows[k] = row
        assignment = budget.plans({m:rows["toy",0,m] for m in l.MODES})
        jobs = {"toy":[assignment]}
        for m,g in grid.items():
            k = ("toy",0,m)
            fits[k] = json.loads(l.encode(audit.evaluate(k,g,info,rows[k],assignment)))
            records.validate(fits[k],doc,rows,jobs)
    return doc,rows,fits,jobs


@pytest.mark.parametrize("target",["cut","choice","top","nesting","design","test","forest","shared",
                                   "rebuild","state","direct","prefix","winner","clock","negative",
                                   "law","bound","votes","mixture","jensen","changed","alternative"])
def test_damage_detected(demo,target):
    doc,rows,fits,jobs = copy.deepcopy(demo)
    k = ("toy",0,"corner")
    row,fit = rows[k],fits[k]
    item = fit["entries"][0]
    game = fit["results"]["vote"]["display"]
    if target=="cut":
        row["paths"][1]["rounds"] += 1
    elif target=="choice":
        row["best"] = (row["best"]+1)%6
    elif target=="top":
        game["signed"] = 97
    elif target=="nesting":
        game.update(free10=2,fixed10=1)
    elif target=="design":
        game["design"] = "0"
    elif target=="test":
        item["score"]["loss"] = -1.
    elif target=="forest":
        item["structure"]["nodes"] = 10**9
    elif target=="shared":
        item["structure"]["used"] += 1
    elif target=="rebuild":
        item["valid"] = "0"*64
    elif target=="state":
        item["structure"]["gain"] += 10**9
    elif target=="direct":
        item["structure"]["xor"] = 10**9
    elif target=="prefix":
        fit["entries"].pop()
    elif target=="winner":
        item["index"] = -1
    elif target=="clock":
        row["clock"][0]["train"].pop()
    elif target=="negative":
        row["votes"][2]["weights"][0] = -1.
    elif target=="law":
        fit["law"]["all"] += 1
    elif target=="bound":
        row["votes"][0]["bound"] = -1.
    elif target=="votes":
        row["votes"][2]["switches"] = 100000
    elif target=="mixture":
        fit["results"]["vote"]["weights"][0] = -1.
    elif target=="jensen":
        fit["results"]["mean"]["score"]["loss"] = 1000000.
    elif target=="changed":
        fit["results"]["first"]["score"]["digest"] = "0"*64
    elif target=="alternative":
        fit["timing"]["earlier"].pop("vote")
    with pytest.raises(ValueError):
        l.validate({**row,"clock":row["clock"][:1]},doc)
        records.validate(fit,doc,rows,jobs)


def test_cpu_schedule(demo):
    _,rows,fits,jobs = demo
    for m in l.CORE:
        key = ("toy",0,m)
        entry = jobs["toy"][0]
        v = entry["choices"][m]
        for a in ("vote","best"):
            t = budget.times(rows[key],a=="vote")
            assert len(v[a])==sum(z<=entry["cap"] for z in t)
        assert len(v["vote"])<=len(v["best"])
        assert len(v["matched"])==len(v["vote"])==len(v["mean"])
    a,b = (fits["toy",0,m]["entries"][0] for m in ("old","corner"))
    assert a["structure"]["digest"]==b["structure"]["digest"]
    assert a["structure"]["levels"]==b["structure"]["levels"]
    assert a["score"]==b["score"]


@pytest.mark.skipif(os.getenv("BOOSTPATHS_251_AUDIT")!="1" or not l.FITS.exists(),reason="Needs local arrays and records")
@pytest.mark.parametrize("m",l.MODES)
def test_rebuild_incumbents_on_smallest_task(m):
    doc,rows,fits = records.verify()
    task = min(doc["meta"],key=lambda t:doc["meta"][t][0]["n"][0])
    k = (task,0,m)
    actual = audit.evaluate(k,doc["grid"][task][0][m],doc["meta"][task][0],rows[k],
                            json.loads(l.LOCK.read_bytes())["jobs"][task][0])
    search.same(json.loads(l.encode(actual)),fits[k])
