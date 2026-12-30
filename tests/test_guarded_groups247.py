"""Native tree readers versus a complete grouped game, including repeated columns."""
from itertools import product
from math import comb

import numpy as np
import pytest

from research.guarded247 import groups, search, ledger as l


@pytest.fixture(scope="module",params=l.LIBS)
def case(request):
    name = request.param
    rng = np.random.default_rng(42)
    x = rng.normal(size=(880,7))
    y = (x[:,0]*x[:,2]+x[:,1]-x[:,3]**2+.3*x[:,6]>0.).astype(int)
    a,model,native,_,_ = search.path(name,search.parameters(name,660,12)[0],
                                     (x[:660],y[:660]),(x[660:],y[660:]),12)
    return name,x[660:665],model,native


@pytest.mark.parametrize("mapping",[[0,1,1,0,2,3,2],[0,0,0,1,2,3,3]])
def test_complete_group_game(case,mapping):
    name,x,model,native = case
    fn = groups.reader(name,native,mapping)
    base,phi = fn(x,x[0])
    mask = np.arange(16)[:,None]>>np.array(mapping)&1
    hybrids = np.where(mask[None],x[:,None],x[0])
    f = model.decision_function(hybrids.reshape(-1,7)).reshape(len(x),16)
    exact = np.zeros_like(phi)
    for j,k in product(range(4),range(16)):
        if not (k>>j)&1:
            exact[:,j] += (f[:,k+(1<<j)]-f[:,k])/(4*comb(3,k.bit_count()))
    tol = 1.e-5 if name=="xgboost" else 1.e-11
    np.testing.assert_allclose(base,f[:,0],rtol=0.,atol=tol)
    np.testing.assert_allclose(phi,exact,rtol=0.,atol=tol)
    np.testing.assert_array_equal(phi[0],np.zeros(4))


def test_reject_incomplete_map_and_nan(case):
    name,x,_,native = case
    with pytest.raises(ValueError):
        groups.reader(name,native,[1]*7)
    with pytest.raises(ValueError):
        groups.reader(name,native,range(7))(x,np.full(7,np.nan))
