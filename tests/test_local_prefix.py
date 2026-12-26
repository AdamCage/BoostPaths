"""Make sure the small prediction-only implementation is the measured procedure."""
import numpy as np
import pytest
from scipy.special import softmax

from boostpaths.local_phase import LocalPhaseBoost
from boostpaths.local_prefix import LocalPrefixBoost


@pytest.mark.parametrize("k", [1, 2, 3, 8])
def test_matches_full_research_model(k):
    rng = np.random.default_rng(8561)
    x = rng.normal(size=(128, 12))
    y = (np.sign(x[:,0])+rng.normal(size=128) if k == 1 else rng.integers(k,size=128))
    xt = rng.normal(size=(520, 12))
    full = LocalPhaseBoost(k=k, seed=5481, controls=False).fit(x,y)
    for c, name in ((0., "hard"), (.15, "post"), (1., "plain")):
        compact = LocalPrefixBoost(k=k, seed=5481, shrink=c).fit(x,y)
        z = full.path(xt, name)
        np.testing.assert_allclose(compact.path(xt), z, atol=1e-13)
        p, tau = compact.predict_with_transition(xt)
        np.testing.assert_array_equal(tau, full.transition(xt))
        np.testing.assert_array_equal(tau[510:516], compact.transition(xt[510:516]))
        np.testing.assert_allclose(p, z[-1,:,0] if k == 1 else softmax(z[-1], axis=1))
        np.testing.assert_allclose(compact.risk_curve(xt), full.risk_curve(xt))
        assert len(compact.trees_) == 65
        if k > 1:
            np.testing.assert_array_equal(compact.predict(xt),p.argmax(axis=1))
            np.testing.assert_allclose(compact.predict_proba(xt),p)
        else:
            np.testing.assert_allclose(compact.predict(xt),p)
            with pytest.raises(ValueError):
                compact.predict_proba(xt)


def test_validation_and_constant_case():
    x = np.ones((30, 2))
    y = np.ones(30)
    m = LocalPrefixBoost(k=1)
    with pytest.raises(ValueError):
        m.transition(x)
    m.fit(x,y)
    np.testing.assert_array_equal(m.transition(x),0)
    np.testing.assert_allclose(m.predict(x),y)
    with pytest.raises(ValueError):
        m.path(x[:, :1])
    with pytest.raises(ValueError):
        LocalPrefixBoost(2).fit(x,y+.1)
    with pytest.raises(ValueError):
        LocalPrefixBoost(1,shrink=-.1).fit(x,y)
