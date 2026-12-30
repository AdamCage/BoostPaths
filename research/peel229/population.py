"""Population checks for one exclusion and the subsequent selector scan."""
from itertools import product
from math import fsum, prod, tanh
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.mixed228.population import _check, _enumerate


SIGNS = (-1, 1)


def _moments(c):
    a, d = [], []
    for x in product(SIGNS, repeat=8):
        l = sum(t*s for t,s in zip(c,x,strict=True))
        lo, hi = tanh((l-1.4)/2), tanh((l+1.4)/2)
        a.append((hi-lo)/2)
        d.append(x[0]*(lo+hi)/2)
    if not min(a) > 0.:
        raise AssertionError("monotonicity")
    return fsum(a)/256, fsum(d)/256, fsum(t*t for t in a)/256


def _design(p, c):
    # Collapse Z to U. The ten remaining signs are equiprobable given U.
    for signs in product(SIGNS, repeat=11):
        u, v, w, *x = signs
        logit = 1.4*(v if u > 0 else w)+fsum(t*s for t,s in zip(c,x,strict=True))
        yield (p if u > 0 else 1-p)/1024, signs, tanh(logit/2)


def _rank(rows, removed=None):
    # Exact first moments of the signed residual, recalculated for every field.
    target = []
    for mass, signs, r in rows:
        centered = r if removed is None else r-removed[1]*signs[removed[0]]
        target.append((mass*centered, signs))
    scores = [fsum(v*signs[j] for v,signs in target) for j in range(11)]
    if removed is not None:
        _check(scores[removed[0]], 0.)
    order = sorted((i for i in range(11) if removed is None or i != removed[0]),
                   key=lambda j: -abs(scores[j]))
    return scores, order[:2]


def _variance(rows, p, k, d):
    # E[R | complete signs] suffices for the first moment. R^2=1 is
    # essential for the second. Enumerate both outcomes explicitly.
    for sign in SIGNS:
        law = []
        for weight, (u,v,w,a,*_), r in rows:
            if u == sign and v != w:
                for y in SIGNS:
                    law.append((weight*(1+y*r)/2, v, a, y))
        mass = fsum(x[0] for x in law)
        _check(mass, (p if sign == 1 else 1-p)/2)
        for t in (0., d, 2*d, -d):
            mean = fsum(m*v*(y-t*a) for m,v,a,y in law)/mass
            var = fsum(m*(v*(y-t*a)-mean)**2 for m,v,a,y in law)/mass
            _check(mean, k*sign)
            _check(var, 1-k*k-d*d+(t-d)**2)


def _projection(c, first, k, second, limit):
    # Integrate all four selector signs and all eight additive signs.
    # Aggregate over the missing bit without using the projection formula.
    chances = (first, .75, .75, .75)
    rows = []
    for z in product(SIGNS, repeat=4):
        mass = prod(q if t > 0 else 1-q for t, q in zip(z,chances,strict=True))/256
        for x in product(SIGNS, repeat=8):
            l = fsum(t*s for t,s in zip(c,x,strict=True))
            response = fsum(v*tanh((l+1.4*v*prod(z))/2) for v in SIGNS)/2
            rows.append((mass, z+x, response))
    mu = 2*first-1
    mu /= 8
    _check(fsum(m*t for m,_,t in rows), k*mu)
    cap = second/(4*k*k)*(256/255)**2
    _check(cap, limit)
    for j in range(4):
        bins = {}
        for m,s,t in rows:
            cell = bins.setdefault(s[:j]+s[j+1:], [0., 0.])
            cell[0] += m
            cell[1] += m*t
        projected = fsum(m*(v/m-k*mu)**2 for m,v in bins.values())
        _check(projected, (2*chances[j]-1)**2*second-(mu*k)**2)
        v0 = 1-mu**2
        if projected > cap*k*k*v0**2+1.e-13 or cap >= 1.:
            raise AssertionError("insufficient score separation")


def _twins(rows, k, scores):
    _check(k, .344691023027)
    _check(scores[3], .414277548448)
    _check(scores[4], scores[3])
    for v in scores[5:]:
        _check(v, .078332268434)
    # Given disagreement of the two additive leaders, even observing U,V,W
    # and all other additive signs cannot predict which leader is correct.
    cells = {}
    for weight, (u,v,w,a,b,*rest), r in rows:
        if a != b:
            cell = cells.setdefault((u,v,w,*rest), [0., 0.])
            cell[0] += weight
            cell[1] += weight*a*r
    _check(fsum(m for m,_ in cells.values()), .5)
    _check(len(cells), 512)
    for mass, signed in cells.values():
        _check(signed/mass, 0.)


def check_population():
    cases = (("mixed", .35, .35, .258964931461),
             ("dominant", 1.65, .35, .289258586358),
             ("twins", 1.65, 1.65, None),
             ("two", 2.8, 1.5, None))
    for name, c1, c2, limit in cases:
        c = (c1,c2)+(.35,)*6
        k,d,second = _moments(c)
        for first in (.25, .5, .75):
            p = .5+(first-.5)/8
            rows = list(_design(p,c))
            scores, pair = _rank(rows)
            _check(scores[0], 0.)
            _check(scores[1], k*p)
            _check(scores[2], k*(1-p))
            _check(scores[3], d)
            if name == "twins":
                _twins(rows,k,scores)
            elif limit is not None:
                old = _enumerate(c1,first)
                _check(p, old[0])
                for value, reference in zip(scores[1:], old[1][4:], strict=True):
                    _check(value, reference)
                _variance(rows,p,k,d)
                _projection(c,first,k,second,limit)
            a,b = pair
            ratio = scores[a]/scores[b]
            if (ratio > 2.) != (name in ("dominant", "two")):
                raise AssertionError("incorrect exclusion")
            if ratio > 2.:
                _check(a, 3)
                residual, pair = _rank(rows, (a,scores[a]))
                for j, value in enumerate(residual):
                    _check(value, 0. if j == a else scores[j])
            expected = {"two": {4, 1 if p >= .5 else 2}, "twins": {3,4}}.get(name, {1,2})
            if set(pair) != expected:
                raise AssertionError((name,p,pair))
            line = (f"{name} p={p:.5f} ratio={ratio:.8f} "
                    f"X1={d:.8f} X2={scores[4]:.8f} k={k:.8f}")
            if limit is not None:
                line += (f" variance={1-k*k:.8f} corrected={1-k*k-(d*d if ratio>2 else 0.):.8f}"
                         f" bound={limit}")
            print(line)
    # Outside the range of 228 the rule can remove a genuine expert.
    rows = list(_design(.7,(.35,)*8))
    scores,pair = _rank(rows)
    if pair != [1,2] or scores[1] <= 2*scores[2]:
        raise AssertionError("unbalanced selector did not trigger")
    _, after = _rank(rows,(1,scores[1]))
    if 1 in after or 2 not in after:
        raise AssertionError("unbalanced selector")


if __name__ == "__main__":
    check_population()
