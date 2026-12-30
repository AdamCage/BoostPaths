"""Audit role selection, recipe equivalence, prediction export and grouped games."""
import pickle

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.compiled_fork import CompiledFork
from boostpaths.mixed_subtree import MixedSubtreeBoost
from boostpaths.ratio_boost import RatioBoost, STRATEGIES
from boostpaths.route_evidence import RouteEvidenceBoost, RouteRule
from boostpaths.route_profiles import estimator,PROFILES
from boostpaths.subtree_trace import trace


def sample():
    rng = np.random.default_rng(191)
    x = rng.normal(size=(500,9))
    y = (np.sign(x[:,0]*x[:,1])+np.sign(x[:,3])+rng.normal(size=len(x)) > 0).astype(int)
    return x,y


@pytest.mark.parametrize("s",(*STRATEGIES,"original"))
def test_zero_fraction_reproduces_reference(s):
    x,y = sample()
    kw = dict(random_state=7,n_estimators=7)
    a = MixedSubtreeBoost(schedule="half",**kw) if s=="original" else RatioBoost(strategy=s,**kw)
    b = RouteEvidenceBoost(rules=(RouteRule(s,0.),)*6,**kw)
    for m in (a,b):
        m.fit(x,y,validation_indices=np.arange(128))
    for k in ("rounds_","weights_","pruning_stats_","validation_loss_"):
        np.testing.assert_array_equal(getattr(a,k),getattr(b,k))
    np.testing.assert_array_equal(a.decision_function(x),b.decision_function(x))


@pytest.mark.parametrize("m",[estimator(p,17,5) for p in PROFILES]+[RatioBoost(n_estimators=4),
                             RouteEvidenceBoost(n_estimators=5)])
def test_reference_and_export(m):
    x,y = sample()
    g = np.arange(x.shape[1])%3
    model = clone(m).fit(x,y,groups=g)
    small = pickle.loads(pickle.dumps(CompiledFork().capture(model)))
    np.testing.assert_array_equal(model.predict_proba(x),small.predict_proba(x))
    z = x[:9]
    reference = x[51]
    base,phi = small.explain(z,reference=reference,groups=g)
    game = np.array([model.decision_function(np.where((1<<g)&i,z,reference)) for i in range(8)])
    np.testing.assert_allclose(base,game[0],atol=1.e-12)
    np.testing.assert_allclose(base+phi.sum(1),game[-1],atol=1.e-12)
    for j in range(3):
        value = sum((game[k+(1<<j)]-game[k])/(6 if k.bit_count()==1 else 3)
                    for k in range(8) if not k&(1<<j))
        np.testing.assert_allclose(phi[:,j],value,atol=1.e-12)
    bias,trees = trace(model,x[0])
    np.testing.assert_allclose(bias+sum(t.contribution for t in trees),game[-1,0],atol=1.e-12)
    if getattr(model,"rules_",None):
        for j,r in enumerate(model.rules_):
            if not r.second:
                for t in model.estimators_[j][-1]:
                    seen = {}
                    for s in t.describe():
                        val = s["family"],s["columns"]
                        assert seen.setdefault(s["level"],val)==val


@pytest.mark.parametrize("r", [RouteRule("bad"),RouteRule("held",1.01),RouteRule("held",-.1),
                               RouteRule(period=0),RouteRule(period=True),RouteRule("original"),
                               RouteRule(prior=0),RouteRule(scale=np.nan),RouteRule(second=0)])
def test_invalid_rules(r):
    with pytest.raises(ValueError):
        RouteEvidenceBoost(n_estimators=1,rules=(r,)*6).fit(*sample())


@pytest.mark.parametrize("m",[RatioBoost(strategy="bad"),RatioBoost(scale=0.),RatioBoost(prior=False),
    RatioBoost(n_estimators=0), RouteEvidenceBoost(rules=()),RouteEvidenceBoost(random_state=-1)])
def test_bad_options(m):
    with pytest.raises(ValueError):
        m.fit(*sample())


@pytest.mark.parametrize("m",[estimator(k,n_estimators=3) for k in PROFILES])
def test_constant(m):
    x = np.zeros((128,4))
    m.fit(x,np.arange(len(x))%2)
    assert not np.any(m.pruning_stats_)
    np.testing.assert_allclose(m.predict_proba(x),.5)
