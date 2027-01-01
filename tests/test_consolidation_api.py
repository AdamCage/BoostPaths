"""Public estimator contract. Fixed synthetic examples, no external data."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths import BoostPathsClassifier
from boostpaths.consolidated._archive import _MAGIC


def synthetic(n=320):
    rng=np.random.default_rng(42)
    a=rng.standard_normal((n,7))
    y=(a[:,0]*1.4+a[:,1]+rng.normal(size=n)>.2).astype(int)
    a[::15,2]=np.nan
    a[:,3]=3.
    a[:,4]=np.nan
    return a,y


def check_model(m,q):
    f=m.decision_function(q)
    p=m.predict_proba(q)
    assert f.shape==(len(q),) and p.shape==(len(q),2)
    assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
    np.testing.assert_allclose(p.sum(1),1.,rtol=0.,atol=1e-14)
    np.testing.assert_allclose(expit(f),p[:,1],rtol=0.,atol=1e-14)
    np.testing.assert_array_equal(m.classes_[p.argmax(1)],m.predict(q))
    b,e=m.explain(q)
    assert e.shape==(len(q),m.n_features_in_)
    np.testing.assert_allclose(b+e.sum(1),f,rtol=0.,atol=1e-8)
    b,e=m.explain(q,reference=q[:1])
    np.testing.assert_allclose(b+e.sum(1),f,rtol=0.,atol=1e-8)
    np.testing.assert_allclose(e[0],0.,rtol=0.,atol=1e-10)
    ref=q[:2]
    b,s=m.shapley(q,reference=ref)
    np.testing.assert_allclose(b,m.decision_function(ref).mean(),rtol=0.,atol=1e-8)
    np.testing.assert_allclose(b+s.sum(1),f,rtol=0.,atol=1e-8)
    for count,last in enumerate(m.staged_decision_function(q),1):
        assert np.isfinite(last).all()
    np.testing.assert_allclose(last,f,rtol=0.,atol=1e-9)
    if not m.fallback_:
        assert count>1


def test_default_and_replay(tmp_path):
    a,y=synthetic()
    m=BoostPathsClassifier(random_state=42).fit(a[:-15],y[:-15])
    assert not m.fallback_ and m.n_models_>=1 and m.profile_ is not None
    assert m.structure_["nodes"]>=m.structure_["trees"]>0
    assert np.array_equal(m.classes_,[0,1]) and m.n_features_in_==a.shape[1]
    check_model(m,a[-15:])
    other=clone(m).set_params(profile=m.profile_)
    assert other.get_params()["random_state"]==42
    other.fit(a[:-15],y[:-15])
    np.testing.assert_allclose(m.decision_function(a[-15:]),other.decision_function(a[-15:]),rtol=0.,atol=1e-9)
    f=tmp_path/"model.bp"
    m.save(f)
    restored=BoostPathsClassifier.load(f)
    np.testing.assert_array_equal(m.predict_proba(a),restored.predict_proba(a))
    raw=f.read_bytes()
    i=len(_MAGIC)
    f.write_bytes(raw[:i]+b"\xfe\xff"+raw[i+2:])
    with pytest.raises(ValueError,match="version"):
        BoostPathsClassifier.load(f)


def test_pandas_schema_unseen_groups_and_weights(tmp_path):
    a,y=synthetic()
    x=pd.DataFrame(a,columns=list("abcdefg"))
    x["city"]=pd.Categorical(["мир","дом",None,"двор"]*80)
    x["rare"]=np.array(["user" if i%45==0 else "other" for i in range(len(x))])
    x["rare"]=x["rare"].astype("string")
    q=x.iloc[-8:].copy()
    q["city"]="новое"
    q["rare"]=None
    labels=np.where(y,"плюс","минус")
    w=np.ones(240)
    w[::4]=.5
    g=np.arange(320)//4
    m=BoostPathsClassifier(random_state=13,profile=0)
    m.fit(x.iloc[:240],labels[:240],sample_weight=w,groups=g[:240],
          eval_set=(x.iloc[240:312],labels[240:312]),eval_groups=g[240:312],eval_sample_weight=np.ones(72))
    assert m.schema_.cats==(7,8)
    assert set(m.classes_)=={"плюс","минус"}
    check_model(m,q)
    m.save(tmp_path/"label.bp")
    r=type(m).load(tmp_path/"label.bp")
    np.testing.assert_array_equal(r.decision_function(q),m.decision_function(q))
    with pytest.raises(ValueError, match="order"):
        r.predict(q.iloc[:,::-1])
    with pytest.raises(ValueError):
        r.predict_proba(q.iloc[:,:-1])
    with pytest.raises(ValueError):
        m.fit(x.iloc[:240],labels[:240],groups=g[:240],
              eval_set=(x.iloc[240:],labels[240:]),eval_groups=g[:80])


def test_time_forward_and_no_reversal():
    x,y=synthetic()
    order=np.arange(len(y))
    x[:,3]=order%9
    m=BoostPathsClassifier(profile=0)
    m.fit(x[:240],y[:240],cat_features=[3],time=order[:240],
          eval_set=(x[240:300],y[240:300]),eval_time=order[240:300])
    check_model(m,x[300:])
    with pytest.raises(ValueError,match="precede"):
        m.fit(x[:240],y[:240],time=order[:240],eval_set=(x[240:],y[240:]),eval_time=order[:80])


def test_reserve_and_negative_inputs(tmp_path):
    a,y=synthetic()
    m=BoostPathsClassifier(budget_seconds=1e-12)
    with pytest.raises(NotFittedError):
        m.predict_proba(a)
    with pytest.raises(ValueError):
        m.fit(a,y*0)
    with pytest.raises(ValueError):
        m.fit(a[:3],np.array([0,1,0]))
    with pytest.raises(ValueError):
        m.fit(a,np.arange(len(y))%3)
    with pytest.raises(ValueError):
        m.fit(a,y,sample_weight=-np.ones(len(y)))
    with pytest.raises(ValueError):
        m.fit(a,y,eval_set=(a[:6],y[:6]))
    with pytest.raises(ValueError):
        m.fit(a,y,time=np.arange(len(y)))
    with pytest.raises(ValueError):
        m.fit(a,y,cat_features=[22])
    with pytest.raises(ValueError):
        clone(m).set_params(profile=0).fit(a,y)
    # Force an overrun even on a coarse process timer.
    from unittest.mock import patch
    from boostpaths.consolidated import _classifier
    import itertools
    ticks=itertools.count()
    with patch.object(_classifier.clock,"process_time",side_effect=lambda:float(next(ticks))):
        with pytest.warns(RuntimeWarning,match="frequency"):
            m.fit(a,y)
    assert m.fallback_ and m.status_=="over_budget" and m.n_models_==0
    check_model(m,a[:3])
    m.save(tmp_path/"prior.bp")
    np.testing.assert_array_equal(BoostPathsClassifier.load(tmp_path/"prior.bp").decision_function(a),
                                  np.full(len(a),m.prior_))


def test_zero_weight_and_failed_refit():
    a,y=synthetic()
    data=a.astype(object)
    data[-1,0]="ignored"
    w=np.ones(len(a))
    w[-1]=0
    m=BoostPathsClassifier(profile=0).fit(data,y,sample_weight=w)
    assert m.schema_.cats==()
    other=BoostPathsClassifier(profile=0).fit(a[:-1],y[:-1])
    np.testing.assert_array_equal(other.decision_function(a),m.decision_function(a))
    with pytest.raises(ValueError):
        m.set_params(random_state=-1).fit(a,y)
    with pytest.raises(NotFittedError):
        m.decision_function(a)


def test_reference_shapley_against_all_substitutions(tmp_path):
    from math import comb
    a,y=synthetic()
    a=a[:,:4].copy()
    a[:,3]=np.arange(len(a))%22
    model=BoostPathsClassifier(profile=0).fit(a[:-10],y[:-10],cat_features=[3])
    model.save(tmp_path/"game.bp")
    restored=type(model).load(tmp_path/"game.bp")
    q,r=a[-4:],a[-6:-4]
    b,phi=restored.shapley(q,reference=r)
    n=a.shape[1]
    games=[]
    for mask in range(1<<n):
        used=(mask & (1<<np.arange(n)))!=0
        games.append(np.mean([restored.decision_function(np.where(used,q,ref)) for ref in r],axis=0))
    np.testing.assert_allclose(b,games[0],rtol=0.,atol=1e-10)
    for j in range(n):
        exact=sum((games[s+(1<<j)]-games[s])/(n*comb(n-1,s.bit_count()))
                  for s in range(1<<n) if not s & (1<<j))
        np.testing.assert_allclose(exact,phi[:,j],rtol=0.,atol=1e-8)


def test_archive_rejects_modified_payload(tmp_path):
    x,y=synthetic()
    m=BoostPathsClassifier(profile=0).fit(x,y)
    p=tmp_path/"test.bp"
    m.save(p)
    data=p.read_bytes()
    p.write_bytes(data[:-1]+bytes([data[-1]^1]))
    with pytest.raises(ValueError,match="checksum"):
        type(m).load(p)
