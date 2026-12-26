"""Isolation and numerical tests of the local phase pilot and weighted second fit."""
import pickle

import numpy as np
import pytest
from scipy.special import softmax

from boostpaths.local_phase import GRID, LocalPhaseBoost, _features, _fit_weighted, _path
from boostpaths.phase_model import fit_path


def sample(k,n=96):
    rng = np.random.default_rng(873829)
    x = rng.normal(size=(n+29,6))
    if k==1:
        y = 2*np.sign(x[:n,0])+.45*x[:n,1]+rng.normal(size=n)
    else:
        y = (rng.integers(0,k,n)+np.sign(x[:n,1]).astype(int))%k
    return x[:n],y,x[n:]


@pytest.fixture(scope="module",params=(1,2,3,8))
def fitted(request):
    k = request.param
    x,y,xt = sample(k)
    return k,LocalPhaseBoost(k=k,seed=2145).fit(x,y),x,y,xt


def test_fully_excluded_training_fold(fitted):
    k,model,x,y,_ = fitted
    # Change every outcome in a complete outer fold. Its assignments must be identical.
    val = model.fold_==1
    modified = y.copy()
    if k==1:
        modified[val] = 100.-modified[val]
    else:
        modified[val] = (modified[val]+1)%k
    alt = LocalPhaseBoost(k=k,seed=2145,controls=False).fit(x,modified)
    np.testing.assert_array_equal(alt.fold_,model.fold_)
    np.testing.assert_array_equal(alt.train_risk_curve_[val],model.train_risk_curve_[val])
    np.testing.assert_array_equal(alt.transition()[val],model.transition()[val])
    np.testing.assert_array_equal(alt.matched_transition_[val],model.matched_transition_[val])
    assert not np.array_equal(alt.rule_.losses,model.rule_.losses)


def test_cv_and_stop_identities(fitted):
    k,m,x,y,xt = fitted
    all_paths = m.paths(xt)
    ordinary = all_paths["plain"]
    np.testing.assert_allclose(ordinary,fit_path(x,y,xt,k,"plain",2145)[:,len(x):],atol=1e-13)
    tau = m.transition(xt)
    assert np.isin(tau,GRID).all()
    np.testing.assert_array_equal(tau,GRID[m.risk_curve(xt).argmin(axis=1)])
    np.testing.assert_array_equal(all_paths["hard"][-1],ordinary[tau,np.arange(len(tau))])
    np.testing.assert_array_equal(all_paths["cv"][-1],ordinary[m.global_transition_])
    for name,prefix in (("post","hard"),("post_global","cv")):
        np.testing.assert_allclose(all_paths[name],.15*ordinary+.85*all_paths[prefix],atol=1e-13)
    for j in range(3):
        fold = m.fold_==j
        np.testing.assert_array_equal(np.sort(m._training["shuffle"][fold]),np.sort(m.transition()[fold]))


def test_train_weighted_cart_and_proximal_descent(fitted):
    k,m,x,y,_ = fitted
    path = m.path()
    target = np.eye(k)[y] if k>1 else y[:,None]
    for step in (1,5,21,34,65):
        old = path[step-1]
        g = np.where(m.transition()<step,.15,1.)
        w = .08*k*(target-(softmax(old,axis=-1) if k>1 else old))
        tree = m.trees_["local"][step-1]
        leaf = tree.apply(x)
        delta = path[step]-old
        for group in np.unique(leaf):
            idx = leaf==group
            optimum = np.average(w[idx],weights=g[idx],axis=0)
            np.testing.assert_allclose(delta[idx],g[idx,None]*optimum[None],atol=1e-13)
        np.testing.assert_allclose((w*delta).sum(),((delta**2)/g[:,None]).sum(),atol=1e-13)
    if k>1:
        nll = -(np.log(softmax(path,axis=-1))*target).sum(axis=(1,2))
    else:
        nll = ((path-target)**2).sum(axis=(1,2))
    assert np.max(np.diff(nll))<1e-10


def test_inference_is_pointwise_and_serializable(fitted):
    k,m,x,y,xt = fitted
    rebuilt = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(rebuilt.transition(xt[::-1])[::-1],m.transition(xt))
    np.testing.assert_allclose(rebuilt.predict(xt[:4]),m.predict(xt)[:4])
    if k>1:
        np.testing.assert_allclose(m.predict_proba(xt).sum(1),1)
        np.testing.assert_array_equal(m.predict_proba(xt).argmax(1),m.predict(xt))
        np.testing.assert_allclose(m.path(xt).sum(axis=-1),0,atol=1e-12)
    else:
        np.testing.assert_allclose(m.predict(xt),m.path(xt)[-1,:,0])
        with pytest.raises(ValueError):
            m.predict_proba(xt)
    assert m.transition().shape==(len(x),)


def test_label_free_features_invariant_to_logit_offset():
    rng = np.random.default_rng(67309)
    p = rng.normal(size=(66,31,8))
    np.testing.assert_allclose(_features(p),_features(p[:,:,::-1]+rng.normal(size=(66,31,1))))


@pytest.mark.parametrize("k",[1,2,8])
def test_constant_gate_reduction(k):
    x,y,xt = sample(k)
    for time in (0,33,65):
        times = np.full(len(y),time)
        trees = _fit_weighted(x,y,k,632,times,1.)
        pred = _path(xt,trees,k,y.mean() if k==1 else 0.,np.full(len(xt),time),1.)
        np.testing.assert_allclose(pred,fit_path(x,y,xt,k,"plain",632)[:,len(x):],atol=1e-12)


def test_edge_cases():
    x,y,xt = sample(3,24)
    tiny = LocalPhaseBoost(8,controls=False).fit(x,np.zeros_like(y))
    assert np.isfinite(tiny.predict_proba(xt)).all()
    flat = LocalPhaseBoost(1,controls=False).fit(x,np.ones_like(y))
    np.testing.assert_array_equal(flat.transition(xt),0)
    np.testing.assert_array_equal(flat.predict(xt),1.)
    with pytest.raises(ValueError):
        flat.path(xt,"shuffle")
    with pytest.raises(ValueError):
        LocalPhaseBoost(2).fit(x,y+3)
    with pytest.raises(ValueError):
        LocalPhaseBoost(2,shrink=0).fit(x,y)
    with pytest.raises(ValueError):
        LocalPhaseBoost(3).fit(x[:4],y[:4])
    with pytest.raises(ValueError):
        tiny.predict(xt[:,:-1])
    with pytest.raises(ValueError):
        LocalPhaseBoost(2).predict(xt)
