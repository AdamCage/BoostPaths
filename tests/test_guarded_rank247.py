"""Reference enumeration, including degenerate faces and a compressed sign cone."""
from itertools import product,combinations

import numpy as np
from scipy.optimize import minimize_scalar
import pytest

from boostpaths.guarded_paths.rank import _hull,_segment,Profile
from boostpaths.guarded_paths.pool import characterize
from boostpaths.capped_paths.joint import transfers


def test_vertex_tangent_and_tiny_cuts():
    for m in ((0,1,1),(0,0,1),(1,-1,0),(1,3,-4),(2.e-250,-1.e-250,1.e-250)):
        a,b = _segment(np.asarray(m))
        for x in (a,b):
            assert abs(sum(x)-1.)<1.e-14 and min(x)>=0.
            assert abs(x@m)<=1.e-14*max(map(abs,m))
    with pytest.raises(ValueError):
        _segment(np.ones(3))
    with pytest.raises(ValueError):
        _segment(np.zeros(3))


def test_normalized_rows_need_only_extremes():
    m = np.array([[1.,-2.,1.],[2.,-4.,2.],[1.,1.,-2.],[1.,-.5,-.5],
                  [1.,.4,.4],[1.,2.,-3.],[1.,2.-2.e-12,-3.+1.e-12]])
    hit,hull,cross = _hull(m,np.array([1.,0.,0.]))
    assert hit is None and 1 not in hull and 3 not in hull and 4 not in hull and cross==6
    m = m/m[:,:1]
    test = np.random.default_rng(42).dirichlet(np.ones(3),size=2000)
    np.testing.assert_allclose((test@m[hull].T).min(axis=1),
                               (test@m[[0,1,2,3,5,6]].T).min(axis=1),rtol=0.,atol=1.e-14)
    hit,hull,_ = _hull(m,np.array([0.,1.,0.]))
    assert hit==0 and hull==[]


def _reference(profile,phi,baseline):
    # No hull, no derivative, all label exchanges for the explicitly small sample.
    y = profile.y
    f = profile.f
    possible = [y.copy()]
    for i,j in product(np.flatnonzero(y),np.flatnonzero(1.-y)):
        z = y.copy()
        z[i],z[j] = 0.,1.
        possible.append(z)
    labels = np.stack(possible)
    def loss(a):
        return np.mean(np.logaddexp(0.,a)-labels*a,axis=1)
    prior = loss(f[:,0])
    def value(w):
        return np.max(loss(f@w)-prior)
    choices = transfers(2,.1,baseline)
    usual = phi[:2].mean(0)@profile.center
    order = np.argsort(-abs(usual),kind="stable")
    opt = np.inf
    for q,i,j,d in product(choices,order[:2],order[2:],(-1,1)):
        line = q@(np.sign(usual[i])*phi[:,i]-d*phi[:,j])-1.e-10
        if line@profile.center<=0.:
            return value(profile.center)
        if min(line)>0.:
            continue
        hits = []
        for u,v in combinations(range(3),2):
            if line[u]*line[v]<0.:
                point = np.zeros(3)
                point[u] = line[v]/(line[v]-line[u])
                point[v] = 1.-point[u]
                hits.append(point)
        a,b = hits
        row = minimize_scalar(lambda t:value(a+t*(b-a)),bounds=(0.,1.),method="bounded",
                              options=dict(xatol=1.e-13))
        opt = min(opt,value(a),value(b),row.fun)
    return opt


@pytest.mark.parametrize("seed",range(16))
def test_compression_matches_all_lines_and_all_exchanges(seed):
    rng = np.random.default_rng(seed)
    y = np.array([0,1]*6)
    f = rng.normal(size=(len(y),3))
    profile = Profile(f,y,pairs=1)
    phi = rng.normal(size=(4,4,3))*.4+rng.normal(size=(4,3))[None]
    baseline = np.array([-3.,2.,-.5,1.]) if seed%2 else None
    r = profile.boundary(phi,fraction=.1,baseline=baseline,k=2)
    truth = _reference(profile,phi,baseline)
    if np.isfinite(truth):
        assert r.upper-r.lower<=2.1e-10
        assert r.lower<=truth+1.e-10 and r.upper>=truth-2.e-8
        assert r.margin<=1.e-10
        assert abs(characterize(f,y,r.weights,1)[1]-r.upper)<1.e-10
        assert r.solved<=r.crossing<=r.contrasts
    else:
        assert r.lower==r.upper==np.inf and r.weights is None


def test_boundary_tie_no_crossing_and_input_shape():
    g = np.random.default_rng(15)
    p = Profile(g.normal(size=(10,3)),np.arange(10)%2)
    pure = np.broadcast_to(np.array([1.,2.,-3.,4.])[None,:,None],(4,4,3))
    assert p.boundary(pure).upper==np.inf
    tie = p.boundary(np.ones_like(pure))
    assert tie.upper==p.optimum.worst and tie.solved==0 and tie.margin<0.
    with pytest.raises(ValueError):
        p.boundary(pure[:3])
    with pytest.raises(ValueError):
        p.boundary(pure,k=4)
