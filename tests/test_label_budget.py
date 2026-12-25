"""Numerical and split checks, no network or private observations."""
import numpy as np
import pytest

from boostpaths import label_budget as b


def toy():
    x=np.random.default_rng(5401).normal(size=(230,7))
    return x,(x[:,0]+.2*x[:,1]>.62).astype("i1")


def test_splits_and_seed_ranges():
    x,y=toy()
    seeds=[b.model_seed(i,r,s,j) for i in range(42) for r in range(8)
           for s in range(5) for j in range(4)]
    assert min(np.diff(seeds))>=8192 and max(seeds)+1280<2**31
    for r in range(8):
        tr,te,folds=b.partition(0,r,y)
        assert len(tr)==128 and not set(tr)&set(te)
        assert sorted(np.concatenate([tr[v] for _,v in folds]))==sorted(tr)
        for a,v in folds:
            assert set(tr[a]).isdisjoint(tr[v])
            assert len(a)+len(v)==128
    with pytest.raises(ValueError):
        b.partition(0,0,np.zeros(len(y),dtype=int))


def test_scores_and_frozen_choice():
    y=np.array([0,1,1,0])
    z=np.array([[1000,0],[-1000,0],[1000,0],[-1000,0]],float)
    a=b.scores(y,z)
    np.testing.assert_allclose(a["logloss"],[500,np.log(2)])
    np.testing.assert_allclose(a["brier"],[.5,.25])
    np.testing.assert_allclose(a["auc"],[.5,.5])
    assert a["constant"]==[0,1]
    x,y=toy()
    tr,te,folds=b.partition(1,0,y)
    a=b.trial("logit",x[tr],y[tr],x[te],y[te],folds,72)
    c=b.trial("logit",x[tr],y[tr],x[te],1-y[te],folds,72)
    assert a["cv"]==c["cv"] and a["logloss"]!=c["logloss"]


@pytest.mark.parametrize("m",b.CONFIG["engines"])
def test_prefix_and_randomness(m):
    if m in ("path","zero","shuffle"):
        lgb=pytest.importorskip("lightgbm")
        if getattr(lgb.basic._LIB,"LGBM_BoostPathsABI",lambda:None)()!=1:
            pytest.skip("Requires the build from 051")
    if m=="xgb":
        pytest.importorskip("xgboost")
    x,y=toy()
    args=(m,x[:128],y[:128],x[128:])
    z,_=b.predict(*args,99,[5,10,20])
    ref,_=b.predict(*args,99,[10])
    np.testing.assert_allclose(z[:,1],ref[:,0],rtol=0,atol=2e-7)
    alt,_=b.predict(*args,8291,[5,10,20])
    assert np.array_equal(z,alt)==(m not in b.RANDOM)
