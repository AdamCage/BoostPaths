"""Time-of-decision and data isolation tests for the prefix-only inference variant."""
import numpy as np
import pytest
from scipy.special import softmax

from boostpaths.local_phase import GRID
from boostpaths.sequential_phase import SequentialPhaseBoost


@pytest.fixture(scope="module",params=(1,2,3,8))
def trained(request):
    k = request.param
    rng = np.random.default_rng(873829)
    x = rng.normal(size=(144,6))
    if k==1:
        y = 2*np.sign(x[:96,0])+.45*x[:96,1]+rng.normal(size=96)
    else:
        z = np.stack([x[:96,j%6]+(j%2)*.4 for j in range(k)],axis=1)
        y = (rng.random((96,1))>softmax(z,axis=1).cumsum(axis=1)).sum(axis=1)
    return SequentialPhaseBoost(k=k,seed=701).fit(x[:96],y),x[:96],y,x[96:]


def test_suffix_cannot_change_a_past_decision(trained):
    m,x,y,xt = trained
    p,tau = m.path_and_transition(xt)
    np.testing.assert_array_equal(m.detector_.times(p),tau)
    rng = np.random.default_rng(701)
    for t in (0,1,5,17,33,49,61):
        changed = p.copy()
        changed[t+1:] = rng.normal(size=p[t+1:].shape)*100.
        other = m.detector_.times(changed)
        np.testing.assert_array_equal(np.minimum(other,t+1),np.minimum(tau,t+1))
        np.testing.assert_array_equal(other<=t,tau<=t)
    np.testing.assert_array_equal(m.transition(xt[::-1])[::-1],tau)
    np.testing.assert_array_equal(m.transition(xt[:1]),tau[:1])
    assert np.isin(tau,GRID).all()


def test_training_fold_excluded_and_gate_applied(trained):
    m,x,y,xt = trained
    idx = m.fold_==0
    other = y.copy()
    other[idx] = 100. if m.k==1 else (other[idx]+1)%m.k
    a = SequentialPhaseBoost(k=m.k,seed=701).fit(x,other)
    np.testing.assert_array_equal(a.train_transition_[idx],m.train_transition_[idx])
    for features in (None,xt):
        p,tau = m.path_and_transition(features)
        for t,tree in enumerate(m.trees_,1):
            v = tree.predict(x if features is None else xt).reshape(-1,m.k)
            np.testing.assert_allclose(p[t]-p[t-1],v*np.where(t>tau,.15,1.)[:,None],atol=1e-12)
    if m.k>1:
        np.testing.assert_allclose(m.predict_proba(xt).sum(1),1)
    else:
        np.testing.assert_allclose(m.predict(xt),m.path(xt)[-1,:,0])


def test_zero_is_valid_transition():
    x = np.arange(60).reshape(30,2)
    m = SequentialPhaseBoost(k=1).fit(x,np.ones(len(x)))
    np.testing.assert_array_equal(m.transition(x),0)
    np.testing.assert_array_equal(m.transition(),0)
    np.testing.assert_array_equal(m.predict(x),1)
