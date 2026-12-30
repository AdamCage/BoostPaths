"""Cross-check grid lifting, repeated fields and exact games against direct prediction."""
from copy import deepcopy
from math import comb
import pickle
import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from boostpaths.fast_routes import CompiledAligned
from boostpaths.aligned_routes import AlignedRouteBoost
from boostpaths.compiled_fork import CompiledFork
from boostpaths.fork_table import ForkTableBoost
from boostpaths.route_profiles import estimator


def problem():
    rng = np.random.default_rng(202)
    x = rng.normal(size=(1450,6))
    y = np.where(np.prod(np.where(x[:,[0,2,3,5]]>-.45,1,-1),axis=1)>0,"red","blue")
    return x,y


@pytest.fixture(scope="module")
def fitted():
    x,y = problem()
    return AlignedRouteBoost(random_state=7,n_estimators=16).fit(x,y)


@pytest.mark.parametrize("d",[1,2,3,5,6])
def test_grouped_game(fitted,d):
    x,y = problem()
    g = np.arange(6)%d
    c = CompiledAligned().capture(fitted)
    assert len(c.origins_)>6
    base,phi = c.explain(x[:4],reference=x[5],groups=g)
    old,v = fitted.explain(x[:4],reference=x[5],groups=g)
    np.testing.assert_array_equal(phi,v)
    np.testing.assert_allclose(base,old,atol=1.e-12,rtol=0.)
    values = np.stack([fitted.decision_function(np.where((1<<g)&mask,x[:4],x[5])) for mask in range(1<<d)])
    for j in range(d):
        target = sum((values[mask+(1<<j)]-values[mask])/(d*comb(d-1,mask.bit_count()))
                     for mask in range(1<<d) if not mask&(1<<j))
        np.testing.assert_allclose(phi[:,j],target,atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(base+phi.sum(1),values[-1],rtol=0.,atol=1.e-12)


def test_cut_equality_and_isolation(fitted):
    x,_ = problem()
    m = deepcopy(fitted)
    c = pickle.loads(pickle.dumps(CompiledAligned().capture(m)))
    for j,levels in enumerate(m.estimators_[0][1]):
        x[:len(levels),j] = levels
        x[200:200+len(levels),j] = np.nextafter(levels,np.inf)
    expected = m.decision_function(x)
    labels = m.predict(x)
    proba = m.predict_proba(x)
    for _,_,_,seq in m.estimators_:
        for t in seq:
            t.coords[:] = 1
            t.values[:] = -5.
    m.weights_[:] = 0.
    np.testing.assert_array_equal(c.decision_function(x),expected)
    np.testing.assert_array_equal(c.predict(x),labels)
    np.testing.assert_array_equal(c.predict_proba(x),proba)


@pytest.mark.parametrize("m",[estimator("shared",42,5),ForkTableBoost(n_estimators=4),
                              AlignedRouteBoost(n_estimators=4,alignment="off")])
def test_prior_families(m):
    x,y = problem()
    m.fit(x,y)
    original = CompiledFork().capture(m)
    c = CompiledAligned().capture(m)
    assert len(c.origins_)==x.shape[1]
    np.testing.assert_array_equal(original.decision_function(x),c.decision_function(x))
    np.testing.assert_array_equal(c.explain(x[:4])[1],original.explain(x[:4])[1])


@pytest.mark.parametrize("kind",["invalid","negative","decreasing","shape","float"])
def test_invalid_coords(fitted,kind):
    m = deepcopy(fitted)
    t = next(t for *_,seq in m.estimators_ for t in seq if len(t.fields))
    if kind=="invalid":
        t.coords[t.fields[0],0]=16
    if kind=="negative":
        t.coords[t.fields[0],0]=-1
    if kind=="decreasing":
        t.coords[t.fields[0],:2]=[12,3]
    if kind=="shape":
        t.coords=t.coords[:0]
    if kind=="float":
        t.coords=t.coords.astype(float)
    with pytest.raises(ValueError):
        CompiledAligned().capture(m)


def test_empty_and_invalid(fitted):
    x,_ = problem()
    c = CompiledAligned()
    for f in (c.decision_function,c.explain):
        with pytest.raises(NotFittedError):
            f(x)
    c.capture(fitted)
    with pytest.raises(ValueError):
        c.explain(x,groups=np.arange(6)+1)
    with pytest.raises(ValueError):
        c.explain(x,reference=np.full(6,np.inf))
    with pytest.raises(TypeError):
        c.capture(object())


def test_no_active_fields():
    x,y = problem()
    x.fill(.1)
    m = AlignedRouteBoost(n_estimators=3).fit(x,y)
    c = CompiledAligned().capture(m)
    np.testing.assert_array_equal(c.decision_function(x),m.decision_function(x))
    assert not c.explain(x[:2])[1].any()
