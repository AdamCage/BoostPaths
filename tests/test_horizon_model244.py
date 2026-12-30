from itertools import combinations
from math import comb
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.canopy_paths import CanopyBoost
from boostpaths.horizon_paths import AdaptiveCanopyBoost
from boostpaths.horizon_paths.model import SETTINGS,choose


def sample():
    rng = np.random.default_rng(25)
    x = rng.normal(size=(520,6))
    label = ((x[:,0]>0)^(x[:,1]>0))
    y = np.where(label,"yes","no")
    return x,y


def test_fit_reproduces_four_searches_and_one_refit():
    x,y = sample()
    va = np.arange(2,len(x),5)
    tr = np.delete(np.arange(len(x)),va)
    args = dict(n_estimators=7,patience=4)
    est = AdaptiveCanopyBoost(**args).fit(x,y,validation_indices=va[::-1])
    fits = [CanopyBoost(mode=m,max_depth=d,learning_rate=r,**args).fit(
        x[tr],y[tr],eval_set=(x[va],y[va])) for m,d,r in SETTINGS]
    for f,curve in zip(fits,est.validation_curves_,strict=True):
        np.testing.assert_array_equal(f.validation_curve_,curve)
    i = min(range(4),key=lambda j:min(fits[j].validation_curve_))
    assert i==est.choice_
    assert est.validation_loss_==min(fits[i].validation_curve_)
    one = clone(fits[i]).set_params(n_estimators=fits[i].n_estimators_).fit(x,y)
    assert (est.mode_,est.max_depth_,est.learning_rate_)==SETTINGS[i]
    assert est.n_estimators_==one.n_estimators_
    for field in ("predict","predict_proba","decision_function"):
        np.testing.assert_array_equal(getattr(est,field)(x),getattr(one,field)(x))
    np.testing.assert_array_equal(est.classes_,["no","yes"])
    np.testing.assert_array_equal(est.model_.rules_,one.rules_)
    assert not hasattr(clone(est),"model_")
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(est)).predict(x),est.predict(x))


def test_native_grouped_explanation_and_audit():
    x,y = sample()
    m = AdaptiveCanopyBoost(n_estimators=5,random_state=5).fit(x,y)
    sample_x = x[:6]
    groups = np.repeat(np.arange(3),2)
    b,phi,witness = m.audit(sample_x,references=x[6:14],m=4,groups=groups,k=2)
    np.testing.assert_allclose(b+phi.sum(axis=1),m.decision_function(sample_x),atol=1.e-12)
    np.testing.assert_allclose(b,m.decision_function(x[6:10]).mean(),atol=1.e-12)
    exact = np.zeros_like(phi)
    for r in x[6:10]:
        for j in range(3):
            for size in range(3):
                for coalition in combinations([q for q in range(3) if q!=j],size):
                    a = np.where(np.isin(groups,coalition),sample_x,r)
                    c = np.where(groups==j,sample_x,a)
                    exact[:,j] += (m.decision_function(c)-m.decision_function(a))/(12*comb(2,size))
    np.testing.assert_allclose(phi,exact,atol=1.e-12)
    assert len(witness)==6
    m2 = clone(m).fit(x,y)
    np.testing.assert_array_equal(m.decision_function(x),m2.decision_function(x))


def test_first_minimum_and_bad_curves():
    assert choose([[2,1,1],[1],[1],[2,1]])==(1.,0,2)
    assert choose([[2.],[1.],[.9],[1.,.9]])==(.9,2,1)
    for paths in ([[1],[2]],[[],[1],[2],[3]],[[1],[np.inf],[2],[3]],[[2],[2],[1],[-.1]]):
        with pytest.raises(ValueError):
            choose(paths)


@pytest.mark.parametrize("ids",[[],[0,0],[1.,2.],[0,520],[0,-1],np.arange(520),
                               np.array([[1,2]]),[True,False]])
def test_bad_partition(ids):
    with pytest.raises(ValueError):
        AdaptiveCanopyBoost(n_estimators=1).fit(*sample(),validation_indices=ids)


def test_refuse_empty_class_and_unfitted_prediction():
    x,y = sample()
    model = AdaptiveCanopyBoost(n_estimators=2)
    with pytest.raises(NotFittedError):
        model.predict(x)
    with pytest.raises(ValueError):
        model.fit(x,y,validation_indices=np.flatnonzero(y=="yes"))
    with pytest.raises(ValueError):
        model.fit(x,np.ones(len(x)))
    with pytest.raises(ValueError):
        model.set_params(validation_fraction=0).fit(x,y)
