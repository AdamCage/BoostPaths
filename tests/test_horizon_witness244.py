"""Independent checks for the fully rational path from exported leaves to a tie."""
from fractions import Fraction as F
from itertools import permutations
from math import factorial
from random import Random
from unittest.mock import patch

import pytest

from research.horizon244 import witness as w


def _coalition(doc,x,z,known):
    a = [u if j in known else v for j,(u,v) in enumerate(zip(x,z))]
    total = F(doc["intercept"])
    for tree in doc["trees"]:
        i = 0
        while type(tree[i])==list:
            j,s,k,t,mask = tree[i]
            address = 2*int(a[j]>s)+int(a[k]>t)
            i = i*2+1+int(bool(mask & (1<<address)))
        total += F(tree[i])
    return total


@pytest.mark.parametrize("seed",range(6))
def test_exact_path_sum_matches_all_permutations(seed):
    rng = Random(441+seed)
    doc = dict(intercept=-.1234,names=list("abcd"),levels=[[0,1,2]]*4,trees=[])
    for _ in range(7):
        internal = [[rng.randrange(4),rng.randrange(2),rng.randrange(4),
                     rng.randrange(2),rng.choice((1,2,4,6,8,12))] for i in range(15)]
        leaves = [rng.uniform(-1.,1.)*2.**rng.randrange(-120,120) for i in range(16)]
        doc["trees"].append(internal+leaves)
    x = [rng.randrange(3) for _ in range(4)]
    z = [rng.randrange(3) for _ in range(4)]
    score,base,values = w.explain(doc,x,z)
    assert score==_coalition(doc,x,z,range(4)) and base==_coalition(doc,x,z,())
    expected = [F(0)]*4
    for order in permutations(range(4)):
        prev = base
        for a,j in enumerate(order):
            now = _coalition(doc,x,z,order[:a+1])
            expected[j] += (now-prev)/factorial(4)
            prev = now
    assert tuple(expected)==values


def test_selected_model_rational_proof():
    with patch.object(w,"signed_radius",side_effect=AssertionError):
        radius = w.verify()
    raw,b,a = w.example()
    proof = w.signed_radius(a,b,2)
    assert proof.critical==(9,8,1) and len(proof.bounds)==1
    assert proof.radius==radius and float(radius)==pytest.approx(.17453887194317533)
    p = (F(1,2),F(1,2),F(0),F(0))
    def weighted(q):
        assert sum(u*v for u,v in zip(q,b))==sum(b[:2])/2
        phi = [sum(u*v for u,v in zip(q,col)) for col in zip(*a)]
        assert sum(phi)+sum(b[:2])/2==raw
        return phi
    def top(phi):
        return sorted(range(len(phi)),key=lambda i:-abs(phi[i]))[:3]
    assert top(weighted(p))==[0,1,9]
    hit = weighted(proof.weights)
    assert hit[8]==hit[9]>1
    after = tuple(u+(u-v)/100 for u,v in zip(proof.weights,p))
    assert min(after)>=0 and max(after)<=F(1,2)
    assert top(weighted(after))==[0,1,8]


def test_witness_validates_input_width_and_levels():
    doc = w.load()
    x = doc["examples"][0]["x"]
    for bad in (x[:-1],[-1]*14):
        with pytest.raises(ValueError):
            w.explain(doc,x,bad)
    v,b,phi = w.explain(doc,x,x)
    assert v==b and not any(phi)
