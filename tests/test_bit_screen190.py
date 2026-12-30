"""Compare every bit-parallel score with the dense, signed design."""
import numpy as np
import pytest

from boostpaths.bit_screen import packed, scores, subsets, screened
from boostpaths.fork_table import coordinates,dictionary
from boostpaths.contrast_kernel import bin_columns


@pytest.mark.parametrize("n", (1,2,31,63,64,65,127,129,512))
@pytest.mark.parametrize("d", (4,8))
def test_scores(n,d):
    rng = np.random.default_rng(190+n)
    x = rng.normal(size=(n+8,d))
    grid,cuts = bin_columns(x,96)
    sizes = np.asarray([len(c)+1 for c in cuts])
    coords = coordinates(sizes)
    rows = rng.permutation(len(x))[:n]
    cols = rng.permutation(d)
    g,h = rng.normal(size=len(x)),rng.uniform(.001,.25,len(x))
    terms = subsets(d)
    actual = scores(*packed(grid,coords,cols,rows,g,h),terms,n,4.)
    q = g[rows]-h[rows]*(g[rows].sum()/h[rows].sum())
    q = np.rint(7*q/max(1e-15,np.max(np.abs(q)))).astype(int)
    signs = np.array([1-2*(coords[k,grid[k,rows]]>=8) for k in cols]+[np.ones(n)])
    z = signs[terms].prod(axis=1)
    z -= z.mean(axis=1)[:,None]
    expected = (z@q)**2/((z*z).sum(axis=1)+4.)
    np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=1.e-12)


@pytest.mark.parametrize("d", (2,3,4,8,24))
@pytest.mark.parametrize("fraction", (0.,.5,1.))
def test_menu_and_masks(d,fraction):
    rng = np.random.default_rng(191)
    x = rng.normal(size=(320,d))
    grid,cuts = bin_columns(x,96)
    sizes = np.asarray([len(c)+1 for c in cuts])
    coords = coordinates(sizes)
    cols = rng.permutation(d)
    seed = [191,d]
    baseline = dictionary(cols,sizes,seed,"surface")
    for g in (rng.normal(size=320),np.ones(320)):
        result = screened(grid,coords,cols,sizes,np.arange(320),g,np.ones(320),seed,4.,fraction)
        tests,masks,dims = result
        np.testing.assert_array_equal(dims,baseline[2])
        for k in (2,3,4):
            group = masks[tests[:,0]==k]
            assert len(group)==len(set(group))
            for t,mask in zip(tests[tests[:,0]==k],group,strict=True):
                assert int(mask)==sum(1<<int(np.flatnonzero(cols==j)[0]) for j in t[1:k+1])
        if fraction==0.:
            for a,b in zip(result,baseline,strict=True):
                np.testing.assert_array_equal(a,b)


def test_orders():
    assert subsets(24).shape == (12926,4)
    with pytest.raises(ValueError):
        subsets(25)
