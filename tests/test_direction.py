"""Cross-fitting, optimization, invariances and estimator behaviour."""
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from boostpaths import direction as d


def sample(n=54):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, 4))
    return x, (x[:, 0]+.5*x[:, 1]+rng.normal(size=n) > 0).astype(int)


def test_pilot_blocks_and_oof_factor():
    x, y = sample()
    f = d.pilot_factor(x, y, seed=7)
    p = f @ f.T
    assert np.trace(p) > 0 and np.linalg.eigvalsh(p)[-1] < 1
    np.testing.assert_allclose(p.sum(axis=1), 0., atol=1e-12)
    covered = []
    for j, (v, pairs) in enumerate(d.pilot_blocks(len(x), 7)):
        covered.extend(v)
        yy = y.copy()
        yy[v] = 1-y[v]
        np.testing.assert_array_equal(f[v], d.pilot_factor(x, yy, seed=7)[v])
        assert len(pairs) == 4
        contrasts = []
        for a,b,seed in pairs:
            assert len(a) == len(b) == 4*(len(x)-len(v))//5
            assert len(np.unique(a)) == len(a) and len(np.unique(b)) == len(b)
            assert not np.intersect1d(v, np.r_[a,b]).size
            u = np.random.default_rng(seed).random((64,7,x.shape[1]))
            contrasts.append(d.pilot(x[a], y[a].astype(float), x[v], u, False) -
                             d.pilot(x[b], y[b].astype(float), x[v], u, False))
        c = np.array(contrasts).T
        c -= c.mean(0)
        expected = c @ np.linalg.inv(c.T@c+np.eye(4)) @ c.T
        np.testing.assert_allclose(p[np.ix_(v,v)], expected, atol=1e-12)
        assert np.all(p[np.ix_(v,np.setdiff1d(np.arange(len(y)), v))] == 0)
    np.testing.assert_array_equal(sorted(covered), np.arange(len(y)))


def test_fit_replay_and_zero():
    x,y = sample()
    a = d.DirectionBoost(seed=3).fit(x,y)
    z = d.DirectionBoost(strength=0).fit(x,y)
    assert a.trace_ > 0 and z.trace_ == 0
    assert a.n_estimators_ == z.n_estimators_ == 64
    for i in range(16):
        assert a.trees_[i].splits == z.trees_[i].splits
        np.testing.assert_array_equal(a.trees_[i].weights,z.trees_[i].weights)
    assert not np.allclose(a.predict_proba(x),z.predict_proba(x))
    path = a.predict_prefixes(x, range(65))
    loss = np.mean(np.logaddexp(0., path)-y[:,None]*path, axis=0)
    np.testing.assert_allclose(loss,a.train_loss_)
    assert np.max(np.diff(loss)) <= 1.e-12
    np.testing.assert_allclose(path[:, -1], a.initial_ + .1*sum(t.predict(x) for t in a.trees_))
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(a)).predict(x),a.predict(x))
    assert not any(isinstance(v, np.ndarray) and v.size >= len(x) for v in vars(a).values())
    np.testing.assert_array_equal(a.predict_proba(x[3:9]),a.predict_proba(x)[3:9])


def test_constant_class_and_unsplittable():
    x, y = sample(21)
    for label in (0,1):
        m = d.DirectionBoost().fit(x,np.full(len(x),label))
        assert not m.trees_
        np.testing.assert_allclose(m.predict_proba(x)[:,1], (label*len(y)+.5)/(len(y)+1))
        c = d.CalibratedDirectionBoost().fit(x,np.full(len(x),label))
        assert c.fallback_
        np.testing.assert_allclose(c.predict_proba(x),m.predict_proba(x))
    m = d.DirectionBoost(start=1).fit(np.ones_like(x),y)
    assert all(not t.splits for t in m.trees_)
    assert np.ptp(m.decision_function(x))==0


def test_regression_pilot_and_affine_equivariance():
    x,_ = sample(42)
    y = x[:,0]+x[:,1]**2
    m = d.DirectionBoost(seed=99,regression=True).fit(x,y)
    m2 = d.DirectionBoost(seed=99,regression=True).fit(x,5+2*y)
    np.testing.assert_allclose(m2.predict(x), 5+2*m.predict(x),atol=1.e-10)
    assert m.trace_ > 0 and np.max(np.diff(m.train_loss_)) <= 1e-12
    v = next(d.pilot_blocks(len(y),99))[0]
    other = y.copy()
    other[v] += 800.
    np.testing.assert_array_equal(d.pilot_factor(x,y,99,regression=True)[v],
                                  d.pilot_factor(x,other,99,regression=True)[v])
    with pytest.raises(ValueError):
        m.predict_proba(x)


def test_calibrated_replay_and_folds():
    x,y = sample()
    folds = list(StratifiedKFold(3,shuffle=True,random_state=8).split(x,y))
    m = d.CalibratedDirectionBoost(seed=10).fit(x,y,folds=folds)
    oof = np.zeros(len(x))
    for k,(a,b) in enumerate(folds):
        oof[b] = d.DirectionBoost(seed=10+k*8192).fit(x[a],y[a]).decision_function(x[b])
    a,b = d.calibration_params(oof,y)
    z = d.DirectionBoost(seed=10+3*8192).fit(x,y).decision_function(x)
    np.testing.assert_allclose(m.predict_proba(x)[:,1],expit(a*z+b),atol=1.e-12)
    assert a >= 0
    with pytest.raises(ValueError):
        d.CalibratedDirectionBoost().fit(x,y,folds=[folds[0]]*3)


@pytest.mark.parametrize("kw", [dict(depth=3),dict(min_leaf=0),dict(rate=0),dict(rate=2),
                                dict(strength=-1),dict(rounds=1.5),dict(beta=0),
                                dict(seed=-1),dict(rho=0),dict(start=0)])
def test_bad_parameters(kw):
    with pytest.raises(ValueError):
        d.DirectionBoost(**kw).fit(*sample())


def test_bad_data_and_unfitted():
    x,y = sample()
    with pytest.raises(ValueError):
        d.DirectionBoost().predict(x)
    with pytest.raises(ValueError):
        d.DirectionBoost().fit(x, y+1)
    with pytest.raises(ValueError):
        d.DirectionBoost().fit(x, y[:-1])
    with pytest.raises(ValueError):
        d.DirectionBoost().fit(x*np.nan,y)
    m = d.DirectionBoost(strength=0).fit(x,y)
    with pytest.raises(ValueError):
        m.predict(x[:,:-1])
    with pytest.raises(ValueError):
        m.predict_prefixes(x,[2,1])
    with pytest.raises(ValueError):
        d.fit_tree(x,y,y,np.zeros((2,2)))


def test_calibration_precision_recovery(monkeypatch):
    x,y = sample(128)
    z = x[:,0]
    ab = d.calibration_params(z,y)
    monkeypatch.setattr(d, "minimize", lambda *args,**kwargs:
                        SimpleNamespace(x=ab+np.array([1.e-7, 0.]), success=False, message="test"))
    with pytest.warns(RuntimeWarning, match="Refining affine"):
        a,b = d.calibration_params(z,y)
    error = expit(a*z+b)-y
    np.testing.assert_allclose([error@z+8*(a-1),error.sum()+8*b],0.,atol=1.e-9)


def test_boundary_calibration():
    y = np.tile([0., 1.], 32)
    z = 2.-4.*y
    a,b = d.refine(z,y)
    assert a == 0. and abs(b)<1.e-12
    assert (expit(a*z+b)-y)@z+8*(a-1.) > 0.
    np.testing.assert_allclose(d.calibration_params(z,y), [a,b], rtol=0.,atol=1.e-10)


@pytest.mark.parametrize("regression",[False, True])
def test_pilot_against_recursive_reference(regression):
    rng = np.random.default_rng(374)
    x,y = sample(78)
    if regression:
        y = y + .7*x[:,1]
    query = rng.normal(size=(27,x.shape[1]))
    draws = rng.random((7,7,x.shape[1]))
    data = np.vstack([x,query])
    start = y.mean() if regression else np.log((y.sum()+.5)/(len(y)-y.sum()+.5))
    pred = np.full(len(data),start)

    def branch(indices,node):
        i = indices[indices<len(y)]
        quality = lambda k: grad[k].sum()**2/(3.+hess[k].sum())
        best, mask = quality(i), None
        if node < 7:
            for j,u in enumerate(randoms[node]):
                t = np.quantile([x[i,j].min(),x[i,j].max()],u)
                left = data[:,j]<=t
                l,r = i[left[i]],i[~left[i]]
                if min(len(l),len(r))>=6 and quality(l)+quality(r)>best+1.e-12:
                    best,mask = quality(l)+quality(r),left
        if mask is None:
            pred[indices] -= .07*grad[i].sum()/(3.+hess[i].sum())
        else:
            branch(indices[mask[indices]],node*2+1)
            branch(indices[~mask[indices]],node*2+2)

    for randoms in draws:
        p = pred[:len(y)] if regression else expit(pred[:len(y)])
        grad = p-y
        hess = np.ones(len(y)) if regression else p*(1.-p)
        branch(np.arange(len(data)),0)
    got = d.pilot(x,y.astype(float),query,draws,regression)
    np.testing.assert_allclose(got,pred[len(y):],rtol=0.,atol=1.e-12)
