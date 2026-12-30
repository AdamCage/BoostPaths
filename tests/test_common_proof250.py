"""Independent exact proof certificate and links to the production code."""
import numpy as np
import pytest
from boostpaths.common_paths.path import frontier
from research.common250 import proof,prices
from functools import lru_cache

certificate = lru_cache(maxsize=6)(proof.certificate)


def test_recover_parent_scores():
    # Recover all 7 gains from binary labels, with a fixed count of 128 per cell.
    a,b = np.repeat([0,0,1,1],128),np.repeat([0,1,0,1],128)
    for z in proof.Z:
        y = np.concatenate([(np.arange(128)<64+v).astype(int) for v in z])
        q, = prices.scores(y,a,b,2,.25,8,6.)
        assert np.array_equal(q,[float(x) for x in proof.gains(z)])
    template = np.array([proof.gains(z) for z in proof.Z],float)
    path = frontier(max(template[:,5:].sum(axis=0)),2*np.log(5),[(1,template)])
    assert [k for _,_,k,_,_ in path]==list(range(8,-1,-1))
    for (x,*_), (a,*_) in zip(proof.certificate(),path,strict=True):
        assert abs(float(x-a))<1.e-12


@pytest.mark.parametrize("m",[*range(2,26),32,51,100,254,512])
def test_sharp_on_blocks(m):
    n,scales = proof.blocks(m)
    # Multiply every gain and opening cost by 570*n. Thus all inputs fit
    # exactly into binary64 and no independent block ties can be rounded away.
    rows = [[int(v*570)*s*s for v in proof.gains(z)] for s,size in scales
            for z in (proof.SINGLE if size==1 else proof.Z[:size])]
    outside = max(sum(q[i] for q in rows) for i in [5,6])
    path = frontier(outside,4*570*n,[(1,rows)])
    expected = sorted({t*570*s*s for s,size in scales for t,*_ in certificate(size)})
    assert len(rows)==m and len(path)==proof.bound(m)
    assert [price for price,*_ in path]==expected
    assert [k for _,_,k,_,_ in path]==list(range(len(path)-1,-1,-1))


@pytest.mark.parametrize("n",range(1,33))
def test_bound_with_arbitrary_heterogeneous_gains(n):
    rng = np.random.default_rng(42*n)
    for i in range(3):
        path = frontier(0.,2.,[(j,rng.random((n,7))*12) for j in range(10)])
        assert len(path)<=proof.bound(n)
        assert path[0][2]<proof.bound(n)
