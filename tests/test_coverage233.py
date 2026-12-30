"""Direct set enumeration for the post hoc diagnostic in 233."""
from collections import Counter
from itertools import combinations
import numpy as np
import pytest

from research.official233.coverage import histogram


@pytest.mark.parametrize("p,width,k,rounds",[
    (4,4,4,1),(24,9,2,512),(5,4,2,7),(9,6,4,50),(20,9,4,35),(9,4,4,768),
])
def test_combinatorial_ranks(p,width,k,rounds):
    rng = np.random.default_rng(433)
    cols = np.array([np.sort(rng.permutation(p)[:width]) for _ in range(rounds)])
    table = Counter(subset for row in cols for subset in combinations(row,k))
    counts = [table[s] for s in combinations(range(p),k)]
    np.testing.assert_array_equal(histogram(p,cols,k),np.bincount(counts))


def test_reject_duplicate_or_unsorted_columns():
    for row in ([1,1,2,3],[2,1,3,4],[-1,0,1,2],[0,2,4,5]):
        with pytest.raises(ValueError):
            histogram(5,np.array([row]),2)
