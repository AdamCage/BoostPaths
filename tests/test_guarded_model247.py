import pickle
from itertools import product
from math import comb
import numpy as np
import pytest
from sklearn.base import clone,is_classifier
from sklearn.exceptions import NotFittedError

from boostpaths.guarded_paths import GuardBoost,solve
from boostpaths.guarded_paths.model import compile_forest
from boostpaths.angle_paths import AnglePath
from boostpaths.capped_paths.model import settings


@pytest.fixture(scope="module")
def paths():
    rng = np.random.default_rng(34)
    x = rng.normal(size=(1200,5))
    y = ((x[:,0]*x[:,2]+.35*x[:,1]+.3*rng.normal(size=len(x)))>0).astype(np.int64)
    fitted = [AnglePath(**settings(i,16)).fit(x[:800],y[:800],eval_set=(x[800:1000],y[800:1000]))
              for i in range(3)]
    return x,y,fitted


@pytest.mark.parametrize("weights",[(0.,1.,0.),(.2,.3,.5),(.9,.1,0.)])
def test_compile_preserves_all_grouped_coalitions(paths,weights):
    x,y,fitted = paths
    clf = compile_forest(fitted,weights)
    assert clf.n_estimators_==sum(p.n_estimators_ for p,w in zip(fitted,weights) if w)
    groups = np.array([0,1,0,2,3])
    sample,ref = x[-1],x[-2]
    base,phi = clf.explain(sample[None],reference=ref,groups=groups)
    masks = np.arange(16)[:,None]>>groups&1
    hybrid = np.where(masks,sample,ref)
    vals = np.column_stack([p.decision_function(hybrid) for p in fitted])@weights
    np.testing.assert_allclose(vals,clf.decision_function(hybrid),rtol=0,atol=1.e-12)
    d = np.zeros(4)
    for m,j in product(range(16),range(4)):
        if not (m>>j&1):
            d[j] += (vals[m|(1<<j)]-vals[m])/(4*comb(3,m.bit_count()))
    np.testing.assert_allclose(d,phi[0],rtol=0,atol=1.e-12)
    assert abs(base-vals[0])<1.e-12


@pytest.mark.parametrize("pairs",[None,0,1])
def test_public_fit(paths,pairs):
    x,y,fitted = paths
    clf = GuardBoost(n_estimators=16,pairs=pairs)
    assert is_classifier(clf)
    with pytest.raises(NotFittedError):
        clf.active_paths()
    z = np.where(y,"win","lose")
    got = clone(clf).fit(x[:1000],z[:1000],validation_indices=np.arange(999,799,-1))
    got = pickle.loads(pickle.dumps(got))
    assert len(got.active_paths())>=1
    assert got.n_estimators_==sum(s.stop-s.start for s in got.active_paths().values())
    scores = np.column_stack([p.decision_function(x[800:]) for p in fitted])
    solution = solve(scores[:200],y[800:1000],pairs)
    np.testing.assert_allclose(solution.weights,got.weights_,rtol=0,atol=1.e-10)
    np.testing.assert_allclose(scores[200:]@got.weights_,got.decision_function(x[1000:]),atol=1.e-12)
    np.testing.assert_allclose(got.predict_proba(x[-3:]).sum(axis=1),1.)
    assert set(got.predict(x[1000:]))<=set(z)
    base,phi,bound = got.audit(x[1050:1053],references=x[:8],m=4)
    assert len(bound)==3
    np.testing.assert_allclose(base+phi.sum(axis=1),got.decision_function(x[1050:1053]),atol=1.e-12)


def test_errors(paths):
    x,y,fitted = paths
    for k in (-1,9999,True,1.1):
        with pytest.raises(ValueError):
            GuardBoost(pairs=k).fit(x,y)
    with pytest.raises(ValueError):
        GuardBoost().fit(x,y*0)
    with pytest.raises(ValueError):
        GuardBoost().fit(x,y,validation_indices=np.flatnonzero(y))
    with pytest.raises(ValueError):
        compile_forest(fitted,[1.,1.,0.])
    p = pickle.loads(pickle.dumps(fitted))
    p[2].thresholds_[1][0] -= 1.
    with pytest.raises(ValueError):
        compile_forest(p,[.3,.3,.4])
