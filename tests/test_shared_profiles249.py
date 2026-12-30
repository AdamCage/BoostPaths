"""Independent checks for sharp paired timing envelopes and source weighting."""
from fractions import Fraction as F
from statistics import mean

import pytest

from research.shared249 import ledger as l,sensitivity as s,tables as t


def test_separate_open_and_closed_events():
    sources = "abc"
    start = [((a,j),F(-1 if a!="c" else 1)) for a in sources for j in l.REPS]
    edge = F(1,10)
    path,rows,changes = s.aggregate({(F(0),False):start,
            (edge,False):[(("a",0),F(2))],(edge,True):[(("b",1),F(8))]},sources)
    left,right = [p for p in path if p["radius"]==.1]
    assert left["inclusive"] and left["min_wins"]==1 and left["hi"]==0
    assert not right["inclusive"] and right["min_wins"]==0 and right["hi"]==1
    assert right["lo"]==left["lo"]==float(-F(1,3))
    assert next(z for z in rows if z["task"]=="b" and z["radius"]==.1)["hi"]==-1
    assert all(c["inclusive"] and c["radius"]==.1 and c["start"] for c in changes)


def test_one_sided_majority_without_change_of_mean():
    start = [((a,j),F(100 if a=="c" else 0)) for a in "abc" for j in l.REPS]
    path,_,(neg,votes) = s.aggregate({(F(0),False):start,
            (F(0),True):[((a,j),-F(1,10**12)) for a in "ab" for j in l.REPS],
            (F(1,4),True):[((a,j),-F(2,10**12)) for a in "ab" for j in l.REPS]},"abc")
    assert neg["radius"] is None and not neg["start"]
    assert not votes["inclusive"] and votes["radius"]==.25 and not votes["start"]
    assert path[-2]["max_wins"]==0 and path[-1]["max_wins"]==2


@pytest.fixture(scope="module")
def observed():
    if not (l.FITS.exists() and t.scale.FILE.exists()):
        pytest.skip("Needs the archived validation and evaluation logs")
    return t.tables()


@pytest.mark.parametrize("rival",l.LIBS)
@pytest.mark.parametrize("eps",[F(0),F(1,20),F(1,10),F(1,4)])
def test_extrema_from_all_reachable_outcomes(observed,rival,eps):
    rows = observed["frontiers"]
    vals = {}
    for r in rows:
        if r["rival"]==rival:
            edge = F(r["num"],r["den"])
            if edge<eps or edge==eps and r["inclusive"]:
                vals.setdefault((r["task"],r["split"]),[]).append(r["delta"])
    z, = [r for r in observed["profiles"] if r["rival"]==rival
          and r["radius"]==float(eps) and r["inclusive"]]
    tasks = {r["task"] for r in observed["design"]}
    for op,k,v in ((min,"lo","max_wins"),(max,"hi","min_wins")):
        scores = [mean(op(vals[a,j]) for j in l.REPS) for a in tasks]
        assert z[k]==pytest.approx(mean(scores),abs=1.e-14)
        assert z[v]==sum(d<-1.e-12 for d in scores)


@pytest.mark.parametrize("rule",l.RULES)
def test_independent_aggregate(observed,rule):
    records = t.inputs()[2]
    import json
    jobs = json.loads(l.LOCK.read_bytes())["jobs"]
    for m in l.CORE:
        per_source = []
        for a,batch in jobs.items():
            total = 0.
            for j,job in enumerate(batch):
                i = job["choices"][m]["idx"][rule]
                item, = [v for v in records[a,j,m]["entries"] if v["index"]==i]
                total += item["score"]["loss"]
            per_source.append(total/len(batch))
        selected, = [r for r in observed["summary"]
                     if (r["model"],r["rule"],r["rep"])==(m,rule,"all")]
        assert selected["loss"]==pytest.approx(sum(per_source)/len(per_source),abs=1.e-14)
