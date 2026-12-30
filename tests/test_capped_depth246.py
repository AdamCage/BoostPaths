from itertools import permutations, product
import numpy as np
import pytest
from boostpaths.capped_paths.model import components
from research.capped246.depth import tables


@pytest.mark.parametrize("pooled",[False,True])
def test_shuffle_average_enumerating_permutations(pooled):
    # The null marks change the frontier only. Each path is kept.
    rules = np.zeros((2,7,5),dtype=np.int32)
    rules[:,:,4] = [[12,6,12,8,12,12,12],[6,12,12,12,12,12,12]]
    values = np.random.default_rng(42).normal(size=(2,15))
    seen = []
    for lo,hi in ((0,1),(1,3),(3,7)):
        flags = rules[:,lo:hi,4]
        if pooled:
            all_flags = flags.ravel()
            placements = np.full((len(all_flags),2,hi-lo),12)
            for i in range(len(all_flags)):
                placements[i].flat[i] = 6
        else:
            placements = list(product(*(set(permutations(a)) for a in flags)))
        seen.append(placements)
    trials = []
    for a,b,c in product(*seen):
        alt = rules.copy()
        alt[:,:,4] = np.hstack((a,b,c))
        trials.append(components(alt,values))
    actual = tables(rules,values,pooled=pooled)
    np.testing.assert_allclose(actual,np.mean(trials,axis=0),rtol=0.,atol=2.e-14)


def test_unused_nodes_do_not_count_towards_mark_probability():
    rules = np.full((1,7,5),-1,dtype=np.int32)
    rules[0,[0,1,3,4],4] = [12,6,8,12]
    vals = np.arange(15.).reshape(1,-1)
    first,tail = tables(rules,vals,pooled=True)
    leaves = [2,7,8,9,10]
    np.testing.assert_allclose(first[0,leaves],[0,2,2,3,3])
    np.testing.assert_allclose(tail[0,leaves],[0,4,5,5,6])


@pytest.mark.parametrize("flag",[6,12])
def test_homogeneous_levels_match_real_design(flag):
    rules = np.zeros((5,15,5),dtype=np.int32)
    rules[:,:,4] = flag
    values = np.random.default_rng(10).normal(size=(5,31))
    for pooled in [True,False]:
        np.testing.assert_allclose(tables(rules,values,pooled=pooled),components(rules,values))
