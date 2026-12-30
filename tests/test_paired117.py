"""Direct public API and cross-path substitution checks."""
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError

from boostpaths.compact_six import CompactBoostSix
from boostpaths.joint import PairedPredicateBoost
from boostpaths.paired import PairedTableBoost
from boostpaths.pathcontrast import path_weights


@pytest.mark.parametrize("n",[144,2700])
def test_one_path_swap(n):
    x,y = make_classification(n_samples=n,n_features=13,n_informative=6,random_state=10)
    val = np.arange(n//5)
    opts = dict(n_estimators=7,random_state=118011)
    full = PairedTableBoost(**opts).fit(x,y,validation_indices=val)
    other = PairedTableBoost(mode="compact",**opts).fit(x,y,validation_indices=val)
    prior = CompactBoostSix(**opts).fit(x,y,validation_indices=val)
    assert isinstance(full.estimators_[2],PairedPredicateBoost)
    assert not isinstance(other.estimators_[2],PairedPredicateBoost)
    assert full.estimators_[5].depth == (8 if n>=2700 else 7)
    for i in [0,1,3,4,5]:
        np.testing.assert_array_equal(full.validation_curves_[i],other.validation_curves_[i])
        if i!=5 or n<2700:
            np.testing.assert_array_equal(full.validation_curves_[i],prior.validation_curves_[i])
    rounds,weights = path_weights(full.validation_curves_,len(val))
    np.testing.assert_array_equal(full.rounds_,rounds)
    np.testing.assert_array_equal(full.weights_,weights)
    raw = full.decision_function(x[:5])
    np.testing.assert_allclose(raw,sum(w*m.decision_function(x[:5])
                            for w,m in zip(weights,full.estimators_,strict=True)))
    assert np.max(abs(full.retention_-1))>0.
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(full)).decision_function(x[:5]),raw)


def test_values_brute():
    from test_joint115 import brute
    x,y = make_classification(n_samples=300,n_features=13,n_informative=7,random_state=8)
    groups = np.arange(x.shape[1])%6
    m = PairedTableBoost(n_estimators=11,random_state=91)
    with pytest.raises(NotFittedError):
        m.explain(x[:3])
    model = clone(m).fit(x,np.where(y,"winner","other"))
    ref = x[7]
    b,p = model.explain(x[:3],groups=groups,reference=ref)
    np.testing.assert_allclose(b,model.decision_function(x[7:8])[0],atol=1e-12)
    np.testing.assert_allclose(p,[brute(model,r,ref,groups) for r in x[:3]],atol=1e-11)
    assert np.array_equal(model.classes_,["other","winner"])


def test_reproduction_and_training_only_scores():
    x,y = make_classification(n_samples=200,n_features=7,random_state=33)
    val = np.arange(30)
    a = PairedTableBoost(n_estimators=8,random_state=1).fit(x,y,validation_indices=val)
    b = clone(a).fit(x.copy(),y.copy(),validation_indices=val.copy())
    np.testing.assert_array_equal(a.decision_function(x),b.decision_function(x))
    # Altering only the internal validation labels cannot alter the growing
    # path's fitted trees before the chosen horizon. Validate the first round.
    tr = np.arange(30,len(y))
    c = a._path(2,1,len(tr),x[tr],y[tr])
    f = c.decision_function(x[val])
    assert np.mean(np.logaddexp(0.,f)-y[val]*f)==pytest.approx(a.validation_curves_[2][0])
    with pytest.raises(ValueError):
        clone(a).fit(x,y,validation_indices=[2,2])
    with pytest.raises(ValueError):
        clone(a).fit(x,np.arange(len(y))%3)
