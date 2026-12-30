"""Agreement between the conditional screen, archived paths and predictions."""
from copy import deepcopy

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.collision_paths import CollisionPathBoost
from boostpaths.collision_paths.screen import discover
from boostpaths.conditional_paths import ConditionalPathBoost
from boostpaths.conditional_paths.model import confirm
from boostpaths.fast_routes import CompiledAligned
from boostpaths.scale_paths.trajectory import prepare


@pytest.mark.parametrize("k", [2,3,4])
def test_exact_parity_admission(k):
    rng = np.random.default_rng(9988)
    x = rng.integers(2,size=(1240,14)).astype(float)
    cols = rng.permutation(x.shape[1])[:k]
    y = (x[:,cols].sum(axis=1)%2).astype(int)
    data = prepare(x,96)
    for target in (y,1-y):
        f,_,screen = discover(data[0],data[2],target,987)
        assert set(f)==set(cols)
        result = confirm(data,target,987,screen)
        assert result["passed"] and result["size"]>=2 and result["tail"]<.005
        assert sum(result["counts"])==len(x)-2*len(x)//3
        assert len(result["counts"])==1<<k
        bad = deepcopy(screen)
        bad["table"][0] += 1
        with pytest.raises(ValueError,match="Confirmation table"):
            confirm(data,target,987,bad)


def test_logit_main_effect_and_imbalanced_cells():
    # Keep the second column mostly constant, but leave every cell populated.
    x = np.asarray([[i,j] for i in [0,1] for j in [0,1]
                    for _ in range(1200 if j==0 else 300)],float)
    rng = np.random.default_rng(1455)
    y = (rng.random(len(x)) < np.where(x[:,0]==1,.85,.15)).astype(int)
    enc = prepare(x,96)
    _,_,screen = discover(enc[0],enc[2],y,19)
    assert screen["passed"]
    out = confirm(enc,y,19,screen)
    assert not out["passed"] and out["size"]>1


def test_empty_support_falls_back():
    x = np.zeros((312,3))
    enc = prepare(x,96)
    y = np.arange(len(x))%2
    _,_,screen = discover(enc[0],enc[2],y,122)
    result = confirm(enc,y,122,screen)
    assert result==dict(counts=[],successes=[],size=0,tail=1.,passed=False)


@pytest.mark.parametrize("accept", [False,True])
def test_clone_compiled_identity_and_fallback(accept):
    rng = np.random.default_rng(840)
    n = 820 if accept else 220
    x = rng.integers(2,size=(n,21)).astype(float)
    y = (x[:,[1,8,2]].sum(axis=1)%2).astype(int)
    z = rng.integers(2,size=(51,21)).astype(float)
    a = clone(ConditionalPathBoost(n_estimators=7,random_state=33)).fit(x,y)
    b = CollisionPathBoost(n_estimators=7,random_state=33,mode="fold" if accept else "pure").fit(x,y)
    for phase in ("inner","full"):
        assert a.collision_[phase]["conditional"]["passed"] is accept
    fast = CompiledAligned().capture(a)
    for m in (a,fast):
        np.testing.assert_array_equal(m.decision_function(z), b.decision_function(z))
        ref,phi = m.explain(z,reference=x[5])
        np.testing.assert_allclose(ref+phi.sum(1),m.decision_function(z),atol=1.e-10,rtol=0.)
