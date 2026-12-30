"""Verify the comparison core against its native serialized-tree prediction path."""
import os
import numpy as np
import pytest
from research.common250 import native
from research.common250.interaction import Forest

pytestmark = pytest.mark.skipif(not native.DLL.exists() and os.getenv("BOOSTPATHS_250_AUDIT")!="1",
                                reason="Needs the separately built diversityForest core")


@pytest.mark.parametrize("reverse",[False,True])
@pytest.mark.parametrize("depth,pairs",[(0,0),(6,2),(10,4)])
def test_against_loaded_forest(reverse,depth,pairs):
    rng = np.random.default_rng(557)
    x = rng.integers(0,2,(900,6)).astype(float)
    x[:,2] = rng.normal(size=len(x))
    x[:,3] = 0.
    y = (x[:,0]!=x[:,1]).astype(int)
    y ^= int(y[0]!=reverse)
    hp = dict(trees=32,minimum=5,pairs=pairs,depth=depth,seed=12)
    model = Forest(x,y,**hp)
    for k in (1,11,32):
        a = model.probability(x[:100],trees=k)
        b = model.probability(x[:100],trees=k,reload=True,dummy=2.)
        np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-14)
    assert np.mean((a>.5)==y[:100])>.95
    clone = Forest(x,y,**hp)
    np.testing.assert_array_equal(clone.decision_function(x),model.decision_function(x))
    for arg in (x[:2,:4],x[:0],x*np.nan):
        with pytest.raises(ValueError):
            model.probability(arg)
    model.close()
    with pytest.raises(ValueError):
        model.probability(x)


def test_integrity():
    assert native.DIGEST==native.sha256(native.read_archive()).hexdigest()
    with pytest.raises(ValueError):
        Forest(np.arange(20).reshape(10,2),np.zeros(10),trees=10,minimum=5,pairs=0,depth=0,seed=4)
