from itertools import product
from math import comb

import numpy as np
import pytest

from boostpaths.adaptive_kernel import _check
from research.transfer133 import run as r


@pytest.mark.parametrize("q",[4,6,7])
@pytest.mark.parametrize("mode",["fixed","center"])
def test_enumerated_mass(q,mode):
    n,p,c,k = r.design(16,q,-20,mode)
    out = np.zeros(2)
    for y in product(*(range(m+1) for m in n)):
        mass = np.prod([comb(m,i)*a**i*(1-a)**(m-i) for m,a,i in zip(n,p,y,strict=True)])
        out[int(c@y+k>0)] += mass
    np.testing.assert_allclose(r.exact(n,p,c,k),out,atol=1e-14,rtol=1e-14)


@pytest.mark.parametrize("q",[4,6,7])
def test_score_from_kernel(q):
    n,p,c,k = r.design(128,q,0,"center")
    bits = np.stack((r.X,r.Z))>0
    a = np.arange(400)
    b = 400+np.arange(n.sum())
    maps = np.concatenate((bits.repeat(100,axis=1),bits.repeat(n,axis=1)),axis=1)
    draws = np.random.default_rng(133).binomial(n,p)
    x = np.r_[22,62,38,78]
    y = np.concatenate([np.arange(m)<i for i,m in zip(np.r_[x,draws],np.r_[[100]*4,n],strict=True)])
    scores = [_check(maps,np.zeros(len(y),np.int32),1,i,0,a,b,y-.5,np.full(len(y),.25),
                     2.,True,.65)[0] for i in [0,1]]
    assert scores[1]-scores[0]-.35==pytest.approx((c@draws+k)/r.SCALE,abs=1e-12)


def test_center_is_profiled_score_difference():
    n,p,c,k = r.design(256,7,-20,"center")
    def profile(v):
        # Optimal constant conditional on a fixed prediction.
        offset = (n@(4*(p-.5)-v))/n.sum()
        return n@((p-.5)*(offset+v)-(offset+v)**2/8)
    d = profile(20*r.Z/27)-profile(8*r.X/27)-.35
    assert (c@(n*p)+k)/r.SCALE==pytest.approx(d)
    inject = n@((40*(r.Z>0)-35-8*r.X)/27)
    assert abs(inject)<1e-12


def test_sign_reversal():
    for s in (-20,0,20):
        center,fixed = [r.fit((1024,7,s,m)) for m in ("center","fixed")]
        assert center["target"]>0
        if s<0:
            assert fixed["low"]>.99 and center["high"]<.02
        else:
            assert fixed["wrong"]<center["wrong"]
    rows = list(map(r.fit,r.jobs()))
    assert len(r.tables(rows)["cells"])==108
    rows[0]["wrong"]=2
    with pytest.raises(ValueError):
        r.tables(rows)


def test_atom_at_zero():
    assert np.allclose(r.exact(np.ones(4,int),np.full(4,.5),np.array([1,-1,0,0]),0),[.75,.25])
