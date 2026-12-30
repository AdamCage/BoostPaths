import numpy as np
from boostpaths.radius_pair import RadiusPairBoost, support_weight


def test_radius_is_bounded_and_attenuates_remote_queries():
    np.testing.assert_allclose(support_weight(np.array([0.,1.,4.,4.]),np.array([0.,1.,1.,0.])),
                               [1.,1.,.25,0.])
    x = np.random.default_rng(42).random((4000,2))
    y = (np.sin(x[:,0]*55)*np.sin(x[:,1]*55)>0).astype(int)
    model = RadiusPairBoost(n_estimators=2).fit(x,y)
    assert model.index_ is not None
    far = x[:5]+1e6
    np.testing.assert_allclose(model.decision_function(far),model.base_.decision_function(far),atol=1e-11)
    query = np.vstack([x[:8],far])
    base, phi = model.explain(query, reference=x[18])
    np.testing.assert_allclose(base+phi.sum(axis=1),model.decision_function(query),atol=1e-12)
