"""Cross-check the algebra against direct exact scheduling at events and midpoints."""
from fractions import Fraction as F
from itertools import product
import random

import pytest

from research.shared249 import budget as b


def enumerate_choices(costs,error,floor=2):
    # Enumerate cuts in the one-dimensional space of possible funded budgets.
    lo,hi = 1-error,1+error
    cuts = sorted({q*t for seq in costs.values() for t in seq for q in (lo,hi)})
    states = set()
    for cap in cuts+[(x+y)/2 for x,y in zip(cuts,cuts[1:])]:
        choices = []
        for c in costs.values():
            # Crossing points as a function of one method's factor at this cap.
            points = sorted({lo,hi}|{cap/t for t in c if t and lo<=cap/t<=hi})
            alphas = points+[(x+y)/2 for x,y in zip(points,points[1:])]
            choices.append({(sum(z*t<=cap for t in c),z*c[floor-1]==cap)
                            for z in alphas if z*c[floor-1]<=cap})
        for assignment in product(*choices):
            if any(w for _,w in assignment):
                states.add(tuple(i for i,_ in assignment))
    return states


@pytest.mark.parametrize("seed",range(19))
def test_exact_independent_budget_oracle(seed):
    rng = random.Random(seed)
    costs = {m:sorted(rng.choices(range(8),k=5)) for m in "abcd"}
    choices = {(i,j):b.radius(costs,{"a":i,"b":j}) for i,j in product(range(2,6),repeat=2)}
    events = {v[0] for v in choices.values() if v}
    for eps in events|{F(0),F(1,10),F(2,3)}|{(1+v)/2 for v in events}:
        attainable = {k for k,v in choices.items() if b.attainable(v,eps)}
        exact = {r[:2] for r in enumerate_choices(costs,eps)}
        assert attainable==exact


def test_strict_closed_and_tied_endpoints():
    c = dict(a=[1,4,8],b=[1,6,9])
    assert b.radius(c,{"a":3,"b":2})==(F(1,7),True,"b")
    assert b.radius(c,{"a":3,"b":3}) is None
    d = dict(a=[1,2,4],b=[1,8,11])
    assert b.radius(d,{"a":2,"b":2})==(F(1,3),False,"b")
    assert b.radius(dict(a=[0,0,0],b=[0,0,5]),{"a":3,"b":2})[:2]==(F(0),True)
    assert b.radius(dict(a=[0,0,0],b=[0,0,5]),{"a":2,"b":2}) is None
    assert b.radius(dict(a=[0,0,0],b=[0,0,5]),{"b":3}) is None
    with pytest.raises(ValueError):
        b.radius({"a":[1,3,2]},{})


def test_timing_uses_max_of_sums():
    assert b.times(dict(clock=[dict(train=[8,1,1]),dict(train=[3,5,5])]))==[8,9,13]
