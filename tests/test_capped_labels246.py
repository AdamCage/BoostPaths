from dataclasses import asdict
from itertools import combinations

import numpy as np
import pytest

from boostpaths.capped_paths import model
from boostpaths.capped_paths.certificate import _Loss,first_boundary
from boostpaths.capped_paths.labels import Envelope,envelope
from research.capped246 import labels


@pytest.mark.parametrize("p,location",[(2,0.),(4,0.),(4,1.)])
def test_exhaustive_label_changes(p,location):
    rng = np.random.default_rng(8149)
    n = 8
    raw = rng.normal(size=n)
    y = (raw<.3).astype(int)
    x = rng.normal(size=(n,p))
    x[:,0] = 1.
    theta,fit = model.solve(raw,y,x)
    e = envelope(raw,y,x,theta+location)
    loss = _Loss(raw,y,x)
    direction = np.full((1,p),.4)
    cert = first_boundary(raw,y,x,[.22],direction)
    protected = e.protect(cert.lower)
    for k in range(n+1):
        assert labels.bound(asdict(e),k)==e.excess(k)
        assert (k<=protected)==(e.excess(k)<cert.lower)
        for flip in combinations(range(n),k):
            z = y.copy()
            z[list(flip)] ^= 1
            adjusted,_ = model.solve(raw,z,x)
            gap = loss.cost(adjusted*loss.scale)-fit["cost"]
            assert -1.e-10<=gap<=e.excess(k)+1.e-10
            if k<=protected:
                assert .22+direction[0]@adjusted>0.


def test_ridge_fallback_and_exact_equality():
    e = Envelope(100,.25,.25,5.)
    assert e.excess(5)==.5*(5*.25)**2
    assert e.protect(0.)==-1
    assert e.protect(e.excess(5))==4
    assert e.protect(e.excess(e.n)+.1)==100
    with pytest.raises(ValueError):
        e.protect(float("nan"))
    for v in (False,-1,101,2.1):
        with pytest.raises(ValueError):
            e.excess(v)


def test_local_metric_can_be_tighter():
    n = 4000
    e = envelope(np.zeros(n),np.arange(n)%2,np.ones((n,4)),np.zeros(4))
    assert e.excess(10)<.02*50.*e.global_norm**2
    assert abs(e.residual)<1.e-8
    with pytest.raises(ValueError):
        envelope([0],[1],[[1,2,3,4]],[1,2])
    with pytest.raises(ValueError):
        Envelope(0,1.,1.,0.)
