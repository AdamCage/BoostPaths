from itertools import product

import numpy as np
import pytest

from boostpaths.grown_routes.search import align_step, candidates, extension, grow, seeds


@pytest.mark.parametrize("rngseed",range(6))
def test_extension_matches_brute_force(rngseed):
    rng = np.random.default_rng(rngseed)
    sizes = np.array([3,5,12,16,2,1])
    grid = np.array([rng.integers(n,size=193) for n in sizes],dtype=np.int32)
    rows = rng.permutation(193)[:115]
    cols = np.array([4,1,3,5,0,2])
    used = np.array([1,4])
    cuts = np.array([2,1])
    g,h = rng.normal(size=193),rng.uniform(.01,.25,193)
    ridge = .5
    def score(s):
        return (g[rows]@s-g[rows].sum()*(h[rows]@s)/h[rows].sum())**2/(
            ridge+h[rows].sum()-(h[rows]@s)**2/h[rows].sum())
    base = np.prod(np.where(grid[used][:,rows]<cuts[:,None],-1.,1.),axis=0)
    proposals = [(score(base),-1,-1)]
    for c in cols:
        if c in used:
            continue
        margin = max(1,sizes[c]//8)
        for k in range(margin,sizes[c]-margin+1):
            proposals.append((score(base*np.where(grid[c,rows]<k,-1,1)),c,k))
    best = max(proposals,key=lambda x:x[0])
    got = extension(grid,sizes,cols,rows,g,h,ridge,used,cuts,score(base))
    assert got[1:]==best[1:]
    assert got[0]==pytest.approx(best[0],abs=1.e-10)


@pytest.mark.parametrize("target,seed",[
    ((1,7,1,7),[0]), ((4,4,1,7),[0,1]), ((4,4,4,7),[0,1,2]), ((4,4,4,4),[0,1,2,3])
])
def test_growth_recovers_all_factors_from_exact_moments(target,seed):
    x = np.array(list(product(range(8),repeat=4)),dtype=np.int32).T.copy()
    cols,rows = np.arange(4),np.arange(x.shape[1])
    sizes = np.full(4,8)
    g = .3*np.prod(2*(x>=np.array(target)[:,None])-1,axis=0)
    h = np.full(len(rows),.25)
    _,proposal,cuts = grow(x,sizes,cols,rows,g,h,1.,np.array(seed),np.full(len(seed),4))
    np.testing.assert_array_equal(cuts[np.argsort(proposal)],target)


@pytest.mark.parametrize("d",[2,3,4,8,24])
def test_all_orders_eligible_and_zero_gradients_leave_map_intact(d):
    from math import comb
    rng = np.random.default_rng(42)
    grid = rng.integers(8,size=(d,128),dtype=np.int32)
    sizes = np.full(d,8)
    coords = np.tile(np.arange(1,16,2),(d,1))
    g,h = np.zeros(128),np.full(128,.25)
    assert len(candidates(d))==sum(comb(d,k) for k in range(1,5))
    assert not candidates(d).flags.writeable
    order = list(seeds(grid,coords,np.arange(d),np.arange(128),g,h,1.))
    assert [len(t) for t,_ in order]==list(range(1,min(d,4)+1))
    for mode in ("grow","hybrid"):
        assert align_step(grid,sizes,coords,np.arange(d),np.arange(128),g,h,1.,mode) is coords
