"""Cross-check the registered comparisons and optional finite-draw analysis."""
import math
from statistics import mean

import pytest

from research.corner251 import ledger as l,tables


def test_all_prefixes():
    radius = tables.error_radius(372,6,512)
    assert 42408*math.exp(-2*512*radius**2)==pytest.approx(.05)
    assert tables.error_radius(1,2,512)==pytest.approx(math.sqrt(math.log(40)/1024))
    assert tables.error_radius(372,6,2048)==pytest.approx(radius/2)


@pytest.fixture(scope="module")
def result():
    if not l.FITS.exists():
        pytest.skip("External measurements required")
    return tables.tables()


@pytest.mark.parametrize("m",l.CORE)
def test_decomposition(result,m):
    scores = {(v["task"],v["split"],v["rule"]):v for v in result["panel"] if v["model"]==m}
    for v in result["integration"]:
        if m!=v["model"]:
            continue
        def get(a):
            return scores[v["task"],v["split"],a]
        assert v["delta"]==pytest.approx(get("vote")["loss"]-get("matched")["loss"],abs=1.e-12)
        assert v["shift"]-v["gain"]==pytest.approx(v["delta"],abs=1.e-12)
        assert 0<=v["tv_min"]<=v["tv"]<=v["tv_max"]<=1.+1.e-12
        assert v["nominal"]>=v["half"]>=v["all"]
        assert v["prefix"]==get("vote")["afford"]==get("boot")["afford"]==get("matched")["afford"]


def test_signs_and_deletions(result):
    by_task = {(v["task"],v["model"],v["rule"]):v["loss"] for v in result["sources"]}
    tasks = sorted({t for t,m,a in by_task})
    for v in result["paired"]:
        if v["rep"]!="all":
            continue
        d = sorted(by_task[t,v["method"],v["rule"]]-by_task[t,v["rival"],v["right"]] for t in tasks)
        assert v["low2"]==pytest.approx(mean(d[:-2]),abs=1.e-12)
        assert v["high2"]==pytest.approx(mean(d[2:]),abs=1.e-12)
        n = len(tasks)-sum(abs(x)<=1.e-12 for x in d)
        tail = min(sum(x< -1.e-12 for x in d),sum(x>1.e-12 for x in d))
        p = min(1.,sum(math.comb(n,i) for i in range(tail+1))*2.**(1-n))
        assert v["p"]==p and p<=v["holm"]<=1.
        if v["group"] in ("first","vote","direct"):
            assert v["holm"]<=v["holm9"]<=1.
        else:
            assert v["holm9"] is None
