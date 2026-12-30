"""Nominal ordering must survive physical recoding and arbitrary field games."""
from math import comb
import pickle
import numpy as np
import pytest
from sklearn.base import clone
from boostpaths.field_routes import FieldRouteBoost
from boostpaths.field_routes.codec import blocks,encode
from boostpaths.field_routes.ranks import ordered,pullback
from boostpaths.fork_table import ForkTable,coordinates
from boostpaths.aligned_routes import AlignedRouteBoost


def sample():
    rng = np.random.default_rng(205)
    a = rng.integers(0,4,size=710)
    b = rng.integers(0,3,size=710)
    x = np.column_stack([np.eye(4)[a,1:],rng.normal(size=710),np.eye(3)[b,1:]])
    y = np.where((a%2==1)^(b==1)^(x[:,3]>1.2),"hot","cold")
    return x,y,np.array([0,0,0,1,2,2])


@pytest.mark.parametrize("policy",["compact","pilot","separate"])
def test_group_game_and_relabelling(policy):
    x,y,g = sample()
    p = np.array([2,0,1,3,5,4])
    m = FieldRouteBoost(random_state=7,n_estimators=8,policy=policy)
    other = clone(m).fit(x[:,p],y,groups=g[p])
    m.fit(x,y,groups=g)
    np.testing.assert_array_equal(m.decision_function(x),other.decision_function(x[:,p]))
    np.testing.assert_array_equal(m.predict_proba(x),pickle.loads(pickle.dumps(m)).predict_proba(x))
    for ids in (g,np.arange(6),np.arange(6)%3):
        base,contrib = m.explain(x[:3],groups=ids,reference=x[5])
        d = 1+int(ids.max())
        values = np.stack([m.decision_function(np.where((1<<ids)&i,x[:3],x[5])) for i in range(1<<d)])
        np.testing.assert_allclose(base+contrib.sum(axis=1),values[-1],atol=1.e-10,rtol=0.)
        for j in range(d):
            target = sum((values[mask+(1<<j)]-values[mask])/(d*comb(d-1,mask.bit_count()))
                         for mask in range(1<<d) if not mask&(1<<j))
            np.testing.assert_allclose(contrib[:,j],target,atol=1.e-10,rtol=0.)


@pytest.mark.parametrize("policy",["compact","pilot","separate"])
def test_identity_without_categories(policy):
    x,y,g = sample()
    kw = dict(random_state=11,n_estimators=5)
    a = AlignedRouteBoost(**kw).fit(x,y)
    b = FieldRouteBoost(**kw,policy=policy).fit(x,y)
    assert not b.nominal_.any()
    np.testing.assert_array_equal(a.decision_function(x),b.decision_function(x))


@pytest.mark.parametrize("kind",[1,2,3,4,5,6,7,8])
def test_pullback(kind):
    rng = np.random.default_rng(1307)
    grid = rng.integers(0,8,size=(4,96),dtype=np.uint8)
    sizes = np.full(4,8)
    nominal = np.array([True,False,True,True])
    g,h = rng.normal(size=96),rng.uniform(.1,.25,size=96)
    a = np.arange(60)
    ranked,order = ordered(grid,sizes,np.arange(4),nominal,a,g,h,2.)
    g[60:] = np.nan
    h[60:] = np.nan
    assert np.array_equal(order,ordered(grid,sizes,np.arange(4),nominal,a,g,h,2.)[1])
    nodes = np.array([[kind,0,1,2,3],[1,2,0,0,0],[4,3,0,2,1]],np.int32)
    route = rng.integers(0,2,size=(3,31),dtype=np.uint8)
    t = ForkTable(nodes,route,np.array([2,2]),np.arange(4.),np.arange(4),coordinates(sizes))
    expected = t.indices(ranked)
    pullback(t,sizes,nominal,order)
    np.testing.assert_array_equal(t.indices(grid),expected)


def test_hybrid_semantics():
    x,y,g = sample()
    bodies = blocks(x,g)
    assert [len(b) for b in bodies]==[3,1,2]
    x[0,:3] = 1.
    with pytest.raises(ValueError):
        encode(x,bodies)
    assert encode(x,bodies,strict=False)[0,0]==0.


@pytest.mark.parametrize("opts",[dict(policy="invalid"),dict(n_estimators=-2),dict(random_state=True)])
def test_bad_options(opts):
    x,y,g = sample()
    with pytest.raises(ValueError):
        FieldRouteBoost(**opts).fit(x,y,groups=g)
