"""Independent projection, length sharing and exact six-path attribution checks."""
from itertools import product

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification

from boostpaths.joint_six import PairedPredicateBoostSix, project
from boostpaths.compact_six import CompactBoostSix
from research.six116.run import shared, MODES


@pytest.mark.parametrize("retained",[(.7,.3,1.),(.2,.2,.2),(0.,0.,0.),(1.,1.,1.)])
def test_conditional_table_projection(retained):
    keep = np.array(retained)
    cols = np.array([0,2,1,0])
    cuts = np.array([0.,.5,.1,1.])
    rows = np.array(list(product([-1.,0.5,2.],[-1.,2.],[0.,1.]))+[(1.,1.,1.)]*3)
    values = np.random.default_rng(116).normal(size=16)
    bits = rows[:,cols]>cuts
    indices = bits @ (1<<np.arange(len(cols)))
    dense = project(values,cols,cuts,rows,keep)
    oracle = np.zeros(len(rows))
    levels = sorted({0.,1.,*retained})
    for lo,hi in zip(levels,levels[1:]):
        mask = keep[cols]>(lo+hi)/2
        for i,b in enumerate(bits):
            matched = np.all(bits[:,mask]==b[mask],axis=1)
            oracle[i] += (hi-lo)*values[indices[matched]].mean()
    np.testing.assert_allclose(dense[indices],oracle,atol=1e-14)
    assert dense[indices].mean()==pytest.approx(values[indices].mean())
    assert np.isfinite(dense).all()
    if min(retained)==1.:
        np.testing.assert_array_equal(dense,values)


def test_shared_and_public_estimators():
    x,y = make_classification(n_samples=256,n_features=9,random_state=10)
    tr,val = np.arange(200),np.arange(200,256)
    def create(opts):
        return PairedPredicateBoostSix(n_estimators=9,random_state=116,**opts)
    models = {n:create(cfg) for n,cfg in MODES.items()}
    for n,m in shared(models,x,y,tr,val):
        direct = create(MODES[n]).fit(x,y,validation_indices=val)
        np.testing.assert_array_equal(m.decision_function(x),direct.decision_function(x))
        np.testing.assert_array_equal(m.weights_,direct.weights_)
    prior = CompactBoostSix(n_estimators=9,random_state=116).fit(x,y,validation_indices=val)
    np.testing.assert_array_equal(prior.decision_function(x),models["prior"].decision_function(x))


def test_joint_group_and_state():
    from test_joint115 import brute
    x,y = make_classification(n_samples=160,n_features=8,random_state=33)
    groups = np.arange(8)%4
    m = clone(PairedPredicateBoostSix(n_estimators=8,random_state=42)).fit(x,y)
    base,phi = m.explain(x[:3],reference=x[5],groups=groups)
    np.testing.assert_allclose(phi,[brute(m,v,x[5],groups) for v in x[:3]],atol=1e-11)
    np.testing.assert_allclose(base+phi.sum(1),m.decision_function(x[:3]),atol=1e-11)
    assert np.all((0<m.retention_)&(m.retention_<=1))
    assert m.predict_proba(x).shape==(160,2)


@pytest.mark.parametrize("options",[dict(shrink=-.1),dict(temperature=.0),dict(temperature=np.inf),
                                  dict(focus=1),dict(mode="bad"),dict(patience=False)])
def test_options(options):
    with pytest.raises(ValueError):
        PairedPredicateBoostSix(**options).fit(np.ones((8,2)),np.arange(8)%2)
