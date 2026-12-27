"""Public interface, pairing and resampling checks for 061."""
import numpy as np
import pytest
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from boostpaths.direction_calibration import refine
from boostpaths.maxbias import MaxBiasBoost
from boostpaths.search import SearchBoost


def data(binary=False):
    rng=np.random.default_rng(45)
    x=rng.normal(size=(38,8))
    y=np.arange(len(x))%2
    x[:,1]=.5
    return (x>0).astype(float) if binary else x,y


@pytest.mark.parametrize("binary",[True,False])
@pytest.mark.parametrize("calibrate",[False,True])
def test_original_fb_replay(binary,calibrate):
    x,y=data(binary)
    kw=dict(rounds=12,seed=8,calibrate=calibrate)
    a=MaxBiasBoost(mode="fb",**kw).fit(x,y)
    b=SearchBoost(policy="profile",center=True,**kw).fit(x,y)
    np.testing.assert_array_equal(a.attempts_,b.attempts_)
    np.testing.assert_allclose(a.coef_,b.coef_,atol=1.e-12)
    np.testing.assert_allclose(a.decision_function(x),b.decision_function(x),atol=1.e-12)
    assert a.depth_==(7 if binary else 3)
    for left,right in zip(a.paths_,b.paths_):
        np.testing.assert_array_equal(left.splits,right.splits)
        np.testing.assert_array_equal(left.cuts,right.cuts)
        np.testing.assert_allclose(left.values,right.values,atol=1.e-13)


@pytest.mark.parametrize("mode",["max","gate","shuffle"])
def test_calibration_and_common_folds(mode):
    x,y=data()
    x[:,2]=0.
    x[0,2]=100.
    seed=17
    folds=list(StratifiedKFold(3,shuffle=True,random_state=8).split(x,y))
    kw=dict(rounds=7,mode=mode)
    a=MaxBiasBoost(seed=seed,**kw).fit(x,y,folds=folds)
    oof=np.empty(len(y))
    trials=0
    for i,(tr,va) in enumerate(folds):
        b=MaxBiasBoost(seed=seed+8192*i,calibrate=False,**kw).fit(x[tr],y[tr])
        trials+=b.attempts_.sum()
        oof[va]=b.raw_margin(x[va])
    assert trials==a.inner_trials_
    full=MaxBiasBoost(seed=seed+24576,calibrate=False,**kw).fit(x,y)
    np.testing.assert_array_equal(full.trace_,a.trace_)
    np.testing.assert_allclose(a.coef_,refine(oof,y),rtol=0.,atol=1.e-6)
    np.testing.assert_allclose(a.predict_proba(x)[:,1],expit(a.decision_function(x)))
    np.testing.assert_allclose(a.decision_function(x[::-1])[::-1],a.decision_function(x))
    for path in a.paths_:
        assert np.diff(path.stats[:,2]).max()<1.e-11
    with pytest.raises(ValueError):
        a.fit(x,y,folds=folds[:2])


def test_shuffle_reuses_depth_specific_multisets():
    x,y=data()
    kw=dict(rounds=21,seed=234,calibrate=False)
    m=MaxBiasBoost(**kw).fit(x,y)
    ctrl=MaxBiasBoost(mode="shuffle",**kw).fit(x,y)
    assert (ctrl.trace_[...,3]>0).all() and (m.trace_[...,3]>0).all()
    for path in range(3):
        rng=np.random.default_rng([234,61202,path])
        for depth in range(3):
            ref=rng.permutation(m.trace_[path,:,depth,2])
            np.testing.assert_array_equal(ctrl.trace_[path,:,depth,2],ref)
    assert not np.array_equal(ctrl.trace_[...,2],m.trace_[...,2])


def test_gating_and_fixed_profile():
    x,y=data(True)
    a=MaxBiasBoost(rounds=7,fixed3=True,calibrate=False).fit(x,y)
    b=MaxBiasBoost(rounds=7,fixed3=True,calibrate=False,mode="gate").fit(x,y)
    assert a.depth_==3 and a.trace_.shape==(3,7,3,5) and a.attempts_.max()==3
    np.testing.assert_array_equal(a.paths_[0].splits[0],b.paths_[0].splits[0])
    np.testing.assert_array_equal(b.trace_[...,2],b.trace_[...,0]>1.e-12)
    assert (a.trace_[...,1]>=0).all() and (a.trace_[...,4]>=0).all()
    assert np.all((a.trace_[...,2]>=0.) & (a.trace_[...,2]<=1.))


def test_degenerate_design_and_repeated_fit():
    x,y=data()
    a=MaxBiasBoost(rounds=8,fixed3=True)
    with pytest.raises(ValueError):
        a.raw_margin(x)
    a.fit(x,y)
    assert a.trace_.any()
    a.fit(np.ones_like(x),y)
    assert a.attempts_.sum()==0 and not a.trace_.any()
    assert np.ptp(a.raw_margin(x))==0
    a.fit(x,np.zeros_like(y))
    assert a.fallback_ and not a.trace_.any() and a.depth_==3
    np.testing.assert_allclose(a.predict_proba(x)[:,1],.5/(len(y)+1.))
    with pytest.raises(ValueError):
        a.fit(x,y+1)
    with pytest.raises(ValueError):
        a.fit(x*np.nan,y)


@pytest.mark.parametrize("kw",[dict(mode="unknown"),dict(permutations=1),dict(permutations=True),
                                dict(fixed3=0),dict(seed=-2),dict(rounds=0)])
def test_bad_arguments(kw):
    with pytest.raises(ValueError):
        MaxBiasBoost(**kw).fit(*data())
