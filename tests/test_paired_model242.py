"""TuplePathBoost API, grouped Shapley and the entropy relaxation."""
from itertools import product
from math import comb
import pickle

import numpy as np
import pytest
from scipy.special import softmax
from sklearn.base import clone

from boostpaths.fast_routes import CompiledAligned
from boostpaths.hinge_paths import HingePathBoost
from boostpaths.paired_paths import TuplePathBoost
from boostpaths.paired_paths.model import MODES
from boostpaths.paired_paths.weights import entropy
from research.paired242.certificate import support


@pytest.mark.parametrize("mode",MODES)
def test_inference_projection_and_exact_shapley(mode):
    rng = np.random.default_rng(550)
    x = rng.normal(size=(410,12))
    y = np.where(x[:,1]+x[:,2]*x[:,3]+rng.normal(size=len(x))>.1,"red","blue")
    z = rng.normal(size=(8,12))
    groups = np.r_[np.arange(6), np.arange(6)]
    model = clone(TuplePathBoost(n_estimators=8, random_state=14, mode=mode)).fit(x,y,groups=groups)
    pred = model.decision_function(z)
    base_mode,rule = MODES[mode]
    other = HingePathBoost(n_estimators=8,random_state=14,mode=base_mode).fit(x,y,groups=groups)
    np.testing.assert_array_equal(model.initial_weights_,other.weights_)
    np.testing.assert_array_equal(model.rounds_,other.rounds_)
    np.testing.assert_array_equal(model.pruning_stats_,other.pruning_stats_)
    assert model.context_==other.context_ and model.refinement_==other.refinement_
    assert model.path_variants_==other.path_variants_
    if rule=="single":
        np.testing.assert_array_equal(pred,other.decision_function(z))
    assert set(model.classes_)=={"blue","red"}
    d = model.certificate_
    assert model.tuple_losses_.shape==({1:6,2:21,4:126}[d["k"]],)
    assert d["entropy"]+1.e-12>=d["rate"]
    assert d["loss"]<=d["expected"]+1.e-12
    assert np.isclose(model.weights_.sum(),1.)
    assert model.weight_seconds_>=0
    fast = CompiledAligned().capture(model)
    ref = x[7]
    cube = np.array(list(product([0,1],repeat=6)),bool)
    hybrids = np.where(cube[:,None,groups],z,ref)
    vals = fast.decision_function(hybrids.reshape(-1,12)).reshape(64,-1)
    exact = np.zeros((len(z),6))
    for j in range(6):
        for i in np.flatnonzero(~cube[:,j]):
            exact[:,j] += (vals[i+(32>>j)]-vals[i])/(6.*comb(5,int(cube[i].sum())))
    for obj in (model,fast,pickle.loads(pickle.dumps(model))):
        np.testing.assert_array_equal(obj.decision_function(z),pred)
        base, phi = obj.explain(z, reference=ref, groups=groups)
        np.testing.assert_allclose(phi,exact,rtol=0.,atol=2.e-12)
        np.testing.assert_allclose(base+phi.sum(axis=1),pred,rtol=0.,atol=2.e-12)


def test_invalid_fit_and_no_retained_validation_data():
    x = np.arange(60.).reshape(-1,3)
    y = np.arange(20)%2
    for mode in ("cube",False,None):
        with pytest.raises(ValueError):
            TuplePathBoost(mode=mode).fit(x,y)
    with pytest.raises(ValueError):
        TuplePathBoost().fit(x,y*0)
    with pytest.raises(ValueError):
        TuplePathBoost().fit(x,np.arange(20)%3)
    m = TuplePathBoost(n_estimators=3).fit(x,y)
    assert not hasattr(m,"margin") and not hasattr(m,"bank")
    assert np.isfinite(m.predict_proba(x)).all()


@pytest.mark.parametrize("p",[2,3,6])
def test_supporting_halfspace_has_correct_optimizer(p):
    g = np.arange(p)*.12-.25
    for t in (0.,.01,1.,10.,140.):
        w = softmax(-t*g)
        assert support(g,w@g)==pytest.approx(entropy(w),abs=2.e-12)
    assert support(g,min(g))==0.
    assert support(g,g.mean()+1.)==pytest.approx(np.log(p))
    with pytest.raises(ValueError):
        support(g,min(g)-1.)
