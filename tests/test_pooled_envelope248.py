"""An independent subset oracle and the clipped parabola sweep."""
from itertools import product
import numpy as np
import pytest
from boostpaths.pooled_paths.envelope import optimum


def exhaustive(u,h,w):
    best = 0.
    for mask in product([False,True],repeat=len(u)):
        if not any(mask):
            continue
        i = np.array(mask)
        b = np.average(u[i],weights=w[i])
        best = max(best,float((h[i]-w[i]*(u[i]-b)**2).sum()))
    return best


@pytest.mark.parametrize("seed",range(19))
def test_all_subsets(seed):
    rng = np.random.default_rng(seed)
    n = seed%10+1
    u = rng.normal(size=n)
    h = rng.normal(1.,1.,size=n)
    w = rng.lognormal(0.,2.,size=n)
    actual,beta = optimum(u,h,w)
    assert actual==pytest.approx(exhaustive(u,h,w),abs=1.e-11,rel=1.e-11)
    assert np.maximum(0.,h-w*(u-beta)**2).sum()==pytest.approx(actual,abs=1.e-11)
    j = rng.permutation(n)
    assert optimum(u[j]+2.,h[j],w[j])[0]==pytest.approx(actual,abs=1.e-11)


@pytest.mark.parametrize("u,h,w,value",[
    ([],[],[],0.),([0],[-1],[1],0.),([1],[10],[2],10.),
    ([0,2],[1,1],[1,1],1.),([0,0],[1,1],[1,1],2.),
    ([1,1,1],[1,2,-3],[2,1,3],3.),([0,1],[1,1],[1,1],1.5),
    ([0,0,100,100],[2,3,7,9],[1.e16,1,1.e-1,1.],16.),
    ([-10,1,1],[3,4,5],[1.e16,1.,1.],9.)])
def test_ties_and_disconnected(u,h,w,value):
    q,b = optimum(u,h,w)
    assert q==pytest.approx(value)
    assert np.maximum(0.,h-np.array(w)*(np.array(u)-b)**2).sum()==pytest.approx(q)


@pytest.mark.parametrize("u,h,w",[([1],[2,3],[4]),([np.inf],[1],[2]),([0],[3],[0]),
                                 ([0],[np.nan],[2]),([[1]],[[2]],[[3]])])
def test_domain(u,h,w):
    with pytest.raises(ValueError):
        optimum(u,h,w)
