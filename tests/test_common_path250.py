"""Exact sweep versus exhaustive local assignments, including triple ties."""
from fractions import Fraction as F
import itertools
import random

import pytest

from boostpaths.common_paths.path import at_price,frontier
from boostpaths.common_paths.kernel import MASKS


def exhaustive(axis,fee,offers):
    lines = {0:(F(axis),None,-1)}
    for key,parents in offers:
        for i,m in enumerate(MASKS[:5]):
            for group in itertools.product(range(7),repeat=len(parents)):
                value = sum(F(q[j]) for q,j in zip(parents,group))-F(fee)
                flips = [(m^MASKS[j]).bit_count() for j in group]
                edits = sum(min(a,4-a) for a in flips)
                if edits not in lines or lines[edits][0]<value:
                    lines[edits] = (value,key,i)
    return lines


@pytest.mark.parametrize("seed",range(20))
def test_exact_intersections(seed):
    rng = random.Random(seed)
    n = 1+seed%3
    offers = [(j,[[rng.choice([0,2,2,5,8,.01,1.e-25]) for _ in range(7)] for _ in range(n)])
              for j in range(2)]
    axis,fee = rng.randrange(6),rng.choice([0.,1.5,.1])
    path = frontier(axis,fee,offers)
    assert len(path)<=2*n+1 and path[0][0]==0 and path[-1][2]==0
    assert all(a[0]<b[0] and a[2]>b[2] for a,b in zip(path,path[1:]))
    lines = exhaustive(axis,fee,offers)
    points = sorted({F(0),F(1),F(100)}|{(lines[k][0]-lines[j][0])/(k-j)
                      for k,j in itertools.combinations(lines,2)
                      if (lines[k][0]-lines[j][0])*(k-j)>=0})
    for p in points+[(a+b)/2 for a,b in zip(points,points[1:])]:
        v,k,who,i = max((x-k*p,-k,w,i) for k,(x,w,i) in lines.items())
        assert at_price(path,p)==(v,-k,who,i)


def test_ties_and_rejections():
    assert at_price(frontier(3.,0.,[(0,[[3.]*7])]),0)==(3,0,None,-1)
    assert frontier(2.,2.,[])==[(0,2,0,None,-1)]
    with pytest.raises(ValueError):
        frontier(2.,2.,[(1,[[1.,1.]])])
    with pytest.raises(ValueError):
        frontier(float("nan"),0,[])
    with pytest.raises(ValueError):
        at_price(frontier(0,0,[]),-1)
