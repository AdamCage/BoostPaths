"""An explicit region must route exactly as the trained integer predicate."""
from types import SimpleNamespace
import numpy as np
import pytest

from boostpaths.fork_table import ForkTable, coordinates, ARITY
from boostpaths.partition_table import _encode
from boostpaths.route_rules import regions


@pytest.mark.parametrize("kind",range(9))
def test_exact_bounds(kind):
    sizes = np.array([12,32,5,9])
    coords = coordinates(sizes)
    coords[0,:12] = np.clip(coords[0,:12]+3,0,15)
    cuts = [np.linspace(-2.,2.,n-1) for n in sizes]
    arity = ARITY[kind]
    node = np.array([[kind,*range(arity),*([0]*(4-arity))]],np.int32)
    route = ((np.arange(32)**2+5*np.arange(32))%7).reshape(1,-1).astype(np.uint8)
    tree = ForkTable(node,route,np.array([8]),np.arange(8.),np.arange(arity),coords)
    model = SimpleNamespace(estimators_=[(0,cuts,sizes,[tree])])
    x = np.random.default_rng(42).normal(size=(120,4))
    for j,c in enumerate(cuts):
        x[:len(c),j] = c
        x[55:55+len(c),j] = np.nextafter(c,np.inf)
    boxes = list(regions(model,0,0,0,0))
    assert 1<=len(boxes)<=256
    assert all(b.describe(["a","b","c","d"]) for b in boxes)
    for row,target in zip(x,tree.indices(_encode(x,cuts)),strict=True):
        assert [b.branch for b in boxes if b.contains(row)]==[target]
    for depth,parent in [(1,0),(0,1)]:
        with pytest.raises(IndexError):
            list(regions(model,0,0,depth,parent))
    with pytest.raises(ValueError):
        list(regions(model,0,0,-1,0))
