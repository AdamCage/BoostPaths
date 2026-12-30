"""Cross-check the post hoc directional game without changing any selection."""
import copy
import numpy as np
import pytest

from research.guarded247 import stress,ledger as l


def test_primal_dual_with_integer_exchanges():
    f = np.zeros((12,3))
    f[:3,1] = f[3:6,2] = [3.,1.,1.]
    y = np.repeat([1,0],6)
    probe = stress.audit(f,y,1)
    assert min(probe["a"],probe["b"])==pytest.approx(-1./12.)
    assert probe["left"]==probe["right"]==pytest.approx(1./24.)
    assert stress.audit(f,y,0)["upper"]==pytest.approx(-2.5/12.)


def test_all_directions_agree_with_fixed_weight_decisions():
    if not stress.FILE.exists():
        pytest.skip("No archive")
    doc,rows = l.verify_search()
    results = stress.verify()
    for key,p in results.items():
        v = p["probes"][str(p["k"])]
        assert v["lower"]>0 or v["upper"]<0
        assert (v["lower"]>0)==(rows[key]["pools"]["guard"]["weights"][0]==1.)
    item = copy.deepcopy(p)
    item["probes"]["0"]["b"] = -1.e20
    with pytest.raises(ValueError):
        stress.check(item,rows[key],doc["meta"][key[0]][key[1]])
