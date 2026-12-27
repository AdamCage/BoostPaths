"""Training-set isolation, estimator replay and edge cases for SymmetricBoost."""
import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from boostpaths import symmetric as s


def data(n=72):
    rng=np.random.default_rng(1284)
    x=rng.normal(size=(n,6))
    y=(x[:,0]+x[:,1]*x[:,2]+rng.normal(size=n)>0).astype(int)
    return x,y


SMALL=s.Profile(3,4,1.,24)


@pytest.mark.parametrize("key",s.MODES)
def test_independent_calibration_and_ensemble(key):
    x,y=data()
    folds=list(StratifiedKFold(3,shuffle=True,random_state=28).split(x,y))
    kw=dict(profile=SMALL,members=2,mode=key)
    model=s.CalibratedSymmetricBoost(seed=47,**kw).fit(x,y,folds=folds)
    oof=np.empty(len(y))
    for k,(a,v) in enumerate(folds):
        block=s.SymmetricBoost(seed=47+8192*k,**kw).fit(x[a],y[a])
        oof[v]=block.decision_function(x[v])
    a,b=s.calibration_params(oof,y)
    z=np.mean([p.margins(x,[24])[:,0] for p in model.paths_],axis=0)
    np.testing.assert_allclose(s.SymmetricBoost(seed=47+3*8192,**kw).fit(x,y).decision_function(x),z)
    np.testing.assert_allclose(model.predict_proba(x)[:,1],expit(a*z+b),atol=1.e-13)
    np.testing.assert_array_equal(model.predict(x),(a*z+b>0).astype(int))
    np.testing.assert_equal(model.predict(x),pickle.loads(pickle.dumps(model)).predict(x))


def test_unpenalized_fit_never_uses_pilots(monkeypatch):
    x,y=data()
    def fail(*args):
        raise AssertionError("Unexpected pilot training")
    monkeypatch.setattr(s,"pilot_factor",fail)
    model=s.CalibratedSymmetricBoost(profile=SMALL,members=1).fit(x,y)
    for mode in s.MODES[1:]:
        ref=s.CalibratedSymmetricBoost(profile=SMALL,members=1,mode=mode,strength=0.).fit(x,y)
        np.testing.assert_allclose(model.decision_function(x),ref.decision_function(x),atol=1.e-13)


def test_pilots_use_exact_training_folds(monkeypatch):
    x,y=data()
    folds=list(StratifiedKFold(3,shuffle=True,random_state=86).split(x,y))
    old=s.pilot_factor
    visited=[]
    def record(features,target,seed):
        a=folds[len(visited)][0] if len(visited)<3 else np.arange(len(y))
        np.testing.assert_array_equal(features,x[a])
        np.testing.assert_array_equal(target,y[a])
        visited.append(seed)
        return old(features,target,seed)
    monkeypatch.setattr(s,"pilot_factor",record)
    s.CalibratedSymmetricBoost(profile=SMALL,mode="angle").fit(x,y,folds=folds)
    assert visited==[8192*i for i in range(4)]


def test_binary_profile_is_training_only():
    x,y=data(48)
    x=(x>0).astype(float)
    model=s.SymmetricBoost(adaptive=True,members=1).fit(x,y)
    assert model.profile_==s.BINARY
    pred=model.predict_proba(x)
    query=x.copy()
    query[0,0]=2.
    np.testing.assert_array_equal(model.predict_proba(query)[1:],pred[1:])
    assert model.profile_==s.BINARY
    assert s.choose_profile(query,s.SELECTED,True)==s.SELECTED
    assert s.choose_profile(x,s.SELECTED,False)==s.SELECTED


def test_adaptation_recomputed_inside_each_fold(monkeypatch):
    x,y=data(45)
    x=(x>0).astype(float)
    x[0,0]=2.
    used=[]
    def fake_group(x,y,seed,profile,*args):
        used.append(profile)
        return {"base":[s.Path(0.,x.shape[1],np.array([[-1]]),np.zeros((1,1)),np.zeros((1,1)),None)]}
    monkeypatch.setattr(s,"_fit_group",fake_group)
    rows=np.arange(len(y))
    folds=[(np.setdiff1d(rows,v),v) for v in np.array_split(rows,3)]
    s.CalibratedSymmetricBoost(adaptive=True).fit(x,y,folds=folds)
    assert used==[s.BINARY,s.SELECTED,s.SELECTED,s.SELECTED]


@pytest.mark.parametrize("count",[0,1,2,70,71,72])
def test_constant_rule_and_refit(count):
    x,y=data()
    m=s.CalibratedSymmetricBoost(profile=SMALL,members=1)
    m.fit(x,(np.arange(len(y))<count).astype(int))
    assert m.fallback_
    np.testing.assert_allclose(m.predict_proba(x)[:,1],(count+.5)/73.)
    m.fit(x,y)
    assert not m.fallback_ and len(m.paths_)==1
    assert np.ptp(m.predict_proba(x)[:,1])>0


def test_no_features_or_constant_target():
    x,y=data()
    for vals,t in [(np.ones_like(x),y),(x,np.zeros(len(y)))]:
        m=s.SymmetricBoost(profile=SMALL,members=1,mode="angle").fit(vals,t)
        scores=m.predict_proba(vals)
        assert np.isfinite(scores).all() and np.ptp(scores[:,1])==0


def test_invalid_fold_definitions():
    x,y=data()
    rows=np.arange(72)
    folds=[(np.setdiff1d(rows,v),v) for v in np.array_split(rows,3)]
    a,v=folds[0]
    for bad in (folds[:2],folds[:2]+[folds[0]],[(a.astype(float),v)]+folds[1:],
                [(np.r_[a,v[0]],v)]+folds[1:],[(a,v[:-1])]+folds[1:]):
        with pytest.raises(ValueError):
            s.CalibratedSymmetricBoost(profile=SMALL).fit(x,y,folds=bad)


@pytest.mark.parametrize("args",[dict(seed=-1),dict(members=0),dict(strength=-1.),
                                 dict(profile=SMALL,adaptive=True),dict(start=0),dict(mode="test")])
def test_invalid_kwargs(args):
    with pytest.raises(ValueError):
        s.SymmetricBoost(**args).fit(*data())


@pytest.mark.parametrize("args",[dict(trials=0),dict(depth=11),dict(rounds=0),
                                 dict(rate=1.1),dict(beta=np.nan)])
def test_invalid_profile(args):
    with pytest.raises(ValueError):
        s.Profile(**args)


def test_inference_guards():
    x,y=data()
    m=s.SymmetricBoost(profile=SMALL,members=1)
    with pytest.raises(ValueError):
        m.decision_function(x)
    with pytest.raises(ValueError):
        m.fit(x*np.nan,y)
    with pytest.raises(ValueError):
        m.fit(x,y+1)
    m.fit(x,y)
    with pytest.raises(ValueError):
        m.predict_proba(x[:,:-1])
    for steps in ([25],[0],[3,2],[]):
        with pytest.raises(ValueError):
            m.paths_[0].margins(x,steps)
