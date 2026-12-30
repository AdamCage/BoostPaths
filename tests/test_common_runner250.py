"""Selection, locked records, interpretation and replay audits."""
import copy
import os,json
import numpy as np
import pytest

from research.common250 import audit,data,ledger as l,search,records,budget,native


@pytest.fixture(scope="module")
def demo():
    if not native.DLL.exists() and os.getenv("BOOSTPATHS_250_AUDIT")!="1":
        pytest.skip("Build interaction forest first")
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
            rows[k] = row
            fits[k] = json.loads(l.encode(audit.evaluate(k,g,info,row)))
            records.validate(fits[k],doc,rows)
    return doc,rows,fits


@pytest.mark.parametrize("target",["cut","choice","top","nesting","design","test","forest","common",
                                   "rebuild","state","direct","prefix","winner","clock"])
def test_damage_detected(demo,target):
    doc,rows,fits = copy.deepcopy(demo)
    k = ("toy",0,"common")
    row,fit = rows[k],fits[k]
    item = fit["entries"][0]
    game = item["display"]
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
    elif target=="common":
        item["structure"]["used"] += 1
    elif target=="rebuild":
        item["valid"] = "0"*64
    elif target=="state":
        item["structure"]["gain"] += 10**9
    elif target=="direct":
        item["structure"]["modified"] = 10**9
    elif target=="prefix":
        fit["entries"].pop()
    elif target=="winner":
        item["index"] = -1
    elif target=="clock":
        row["clock"][0]["train"].pop()
    with pytest.raises(ValueError):
        l.validate(row,doc)
        records.validate(fit,doc,rows)


def test_cpu_schedule(demo):
    _,rows,fits = copy.deepcopy(demo)
    group = {m:v for (t,j,m),v in rows.items()}
    for m,row in group.items():
        row["clock"].append(row["clock"][0])
    out = budget.schedule(group)
    for m,v in out["choices"].items():
        if m in l.ALL:
            assert v["count"]["five"]==sum(z<=out["cap5"] for z in budget.times(group[m]))
        if m in l.CORE:
            times = budget.times(group[m])
            assert v["count"]["cpu"]==sum(z<=out["cap"] for z in times)
        assert v["idx"]["first"]==0 and set(v["winners"])=={
            w["index"] for w in fits["toy",0,m]["entries"]}


@pytest.mark.parametrize("target",["depth","axis","root","slope","price","last"])
def test_damage_path(demo,target):
    _,_,fits = demo
    v = copy.deepcopy(fits["toy",0,"template"]["entries"][0]["price"])
    path = v["segments"]
    if target=="depth":
        v["depth"] = 5
    elif target=="axis":
        v["axis"] = 1.e12
    elif target=="root":
        path[0]["start"] = "1"
    elif target=="slope":
        path[0]["edits"] = -1
    elif target=="price":
        v["deployed"] += 1.e4
    else:
        path[-1]["edits"] = 1
    with pytest.raises(ValueError):
        records.check_path(v,7)


@pytest.mark.skipif(os.getenv("BOOSTPATHS_250_AUDIT")!="1" or not l.FITS.exists(),reason="Needs local arrays and records")
@pytest.mark.parametrize("m",l.MODES)
def test_rebuild_incumbents_on_smallest_task(m):
    doc,rows,fits = records.verify()
    task = min(doc["meta"],key=lambda t:doc["meta"][t][0]["n"][0])
    k = (task,0,m)
    actual = audit.evaluate(k,doc["grid"][task][0][m],doc["meta"][task][0],rows[k])
    search.same(json.loads(l.encode(actual)),fits[k])
