"""Corner search, stochastic routing and grouped vote explanations."""
from itertools import product
from math import comb
import numpy as np
import pytest
from sklearn.base import clone
from boostpaths.common_paths import TemplateBoost
from boostpaths.corner_paths import CornerBoost,CornerVote
from boostpaths.corner_paths.ensemble import proposals


def sample(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(500,8))
    x[:,2] = 4.
    x[:,3:6] = np.round(x[:,3:6])
    y = np.where(((x[:,0]<0.)&(x[:,1]>0.))^(x[:,5]>0.)^(rng.random(len(x))<.1),"z","b")
    return x,y


@pytest.mark.parametrize("seed",range(16))
def test_exact_specialization(seed):
    x,y = sample(seed)
    pars = dict(n_estimators=14,max_depth=6,min_leaf=3,max_bins=[2,18,64,128][seed%4],
                interaction=float(seed%2))
    a,b = [v.fit(x[:350],y[:350],eval_set=(x[350:],y[350:])) for v in
           (TemplateBoost(mode="corners",**pars),CornerBoost(**pars))]
    for what in ("rules_","values_","validation_curve_"):
        assert np.array_equal(getattr(a,what),getattr(b,what))
    assert np.array_equal(a.levels_[:,:,:11],b.levels_)
    assert np.array_equal(a.predict_proba(x),b.predict_proba(x))


@pytest.mark.parametrize("seed",range(6))
def test_sampling(seed):
    x,y = sample(seed)
    clf = CornerBoost(n_estimators=9,max_depth=5,random_state=seed,subsample=.75,colsample=.5)
    twin = clone(clf)
    clf.fit(x,y)
    assert np.array_equal(clf.rules_,twin.fit(x,y).rules_)
    assert np.array_equal(clf.values_,twin.values_)
    rng = np.random.default_rng(seed)
    for tree in clf.rules_:
        rng.choice(500,375,replace=False)
        excluded = set(rng.choice(8,4,replace=False))
        assert not excluded.intersection(tree[:,0]) and not excluded.intersection(tree[:,2])


@pytest.mark.parametrize("count",[1,3,6])
def test_vote_and_exact_groups(count):
    x,y = sample(35)
    fit = CornerVote(trials=count,n_estimators=17).fit(x[:350],y[:350],eval_set=(x[350:],y[350:]))
    assert len(fit.models_)==count
    assert [a.get_params() for a in fit.models_]==proposals(17)[:count]
    q,r = x[350:354],x[0]
    group = np.array([0,0,1,1,2,2,3,3])
    base,phi = fit.explain(q,reference=r,groups=group)
    f = fit.decision_function(q)
    np.testing.assert_allclose(base+phi.sum(1),f,atol=1.e-12)
    values = {t:fit.decision_function(np.where(np.array(t)[group],q,r)) for t in product(range(2),repeat=4)}
    for j in range(4):
        result = sum((values[t[:j]+(1,)+t[j+1:]]-v)/(4*comb(3,sum(t)))
                     for t,v in values.items() if not t[j])
        np.testing.assert_allclose(result,phi[:,j],atol=1.e-12)
    assert np.array_equal(fit.predict(q),np.where(f>0,"z","b"))
    np.testing.assert_allclose(fit.predict_proba(q)[:,1],1./(1.+np.exp(-f)))


@pytest.mark.parametrize("attr,value",[("subsample",0),("subsample",True),("colsample",2),
               ("colsample",np.nan),("max_depth",11),("l2",0),("interaction",-1),("random_state",-1)])
def test_invalid(attr,value):
    x,y = sample(7)
    with pytest.raises(ValueError):
        CornerBoost(**{attr:value}).fit(x,y)


@pytest.mark.parametrize("count",[False,-1,0,7,3.8])
def test_bad_proposals(count):
    x,y = sample(72)
    with pytest.raises(ValueError):
        CornerVote(trials=count).fit(x,y,eval_set=(x,y))
