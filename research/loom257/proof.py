"""Numerical checks of the overlap theorem, independent of the tree kernel."""
import json
from math import fsum, log, sqrt
from pathlib import Path
from random import Random
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.offset256 import constant
from research.offset256.proof import envelope, solve


SEED = 257013


def _require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def step(a, roots, weights, tau):
    """Newton iteration on (1). Return magnitude, value and updated roots."""
    r = a*min(roots)/(min(roots)+tau)
    for _ in range(60):
        updated = [sqrt(u*u+w*r*r) for u, w in zip(roots, weights, strict=True)]
        error = r*(1+tau*sum(w/v for w, v in zip(weights, updated)))-a
        if abs(error) <= 1e-14*(1+a):
            charge = 2*tau*sum(v-u for u, v in zip(roots, updated))
            return r, r*(2*a-r)-charge, updated
        r -= error/(1+tau*sum(w*u*u/v**3 for w, u, v in zip(weights, roots, updated)))
    raise ArithmeticError("Sequential solver")


def joint(offers, p, h, tau):
    """Bracket the coupled optimum directly, using a quadratic residual bound."""
    t = [a for a, _ in offers]
    for _ in range(150):
        roots = [sqrt(h*h + fsum(w[i]*b*b for (_, w), b in zip(offers, t))) for i in range(p)]
        factors = [1+tau*sum(x/v for x, v in zip(w, roots)) for _, w in offers]
        # The squared norm of half the gradient bounds the gain from reoptimizing.
        residual = fsum((a-b*f)**2 for (a, _), b, f in zip(offers, t, factors))
        if residual < 1e-20:
            score = fsum(b*(2*a-b) for (a, _), b in zip(offers, t))-2*tau*sum(v-h for v in roots)
            return score, score+residual
        t = [a/f for (a, _), f in zip(offers, factors)]
    raise ArithmeticError("Joint solver")


def audit(offers, p, h, tau, gamma):
    roots, masses, parts = [h]*p, [0.]*p, [0.]*p
    virtual = []
    total = delta = score = 0.
    for a, weights in offers:
        _require(min(weights) >= 0 and abs(sum(weights)-1.) < 1e-14, "Weights")
        r, value, v = step(a, roots, weights, tau)
        total += a*a
        score += value
        copied = [sqrt(w)*r*(1+tau/y) for w, y in zip(weights, v)]
        virtual.append(copied)
        _require(abs(sum(sqrt(w)*c for w, c in zip(weights, copied))-a) < 1e-11, "Copy identity")
        avg = sum(w/y for w, y in zip(weights, v))
        delta += (tau*r)**2*sum(w*(1/y-avg)**2 for w, y in zip(weights, v))
        for i, c in enumerate(copied):
            b, s = solve(c, roots[i], tau)
            _require(abs(b-sqrt(weights[i])*r) < 1e-11, "Independent sequential solution")
            masses[i] += c*c
            parts[i] += s
        roots = v

    eps = 1e-10*(1+total)
    _require(abs(sum(parts)-score) < eps and abs(sum(masses)-total-delta) < eps, "Virtual totals")
    factors, relaxed = [], 0.
    for mass in masses:
        b, s = solve(sqrt(mass), h, tau)
        factors.append(b/sqrt(mass) if mass else 0.)
        relaxed += s
    distance = 0.
    for (_, weights), copied in zip(offers, virtual):
        optimum = [c*f for c, f in zip(copied, factors)]
        proj = sum(sqrt(w)*b for w, b in zip(weights, optimum))
        distance += sum((b-sqrt(w)*proj)**2 for w, b in zip(weights, optimum))

    lower, upper = joint(offers, p, h, tau)
    m = 2 if all(max(w) <= .5 for _, w in offers) else 1
    limit = m*solve(sqrt(total/m), h, tau)[1]
    _require(p*envelope((total+delta)/p, h, tau)-eps <= score <= lower+eps, "Mass bounds")
    _require(upper <= min(limit, relaxed-distance)+eps, "Comparator and projection")
    if h == 2*tau:
        _require(score+eps >= gamma*relaxed, "Universal ratio")
    return distance


def cycle(count, mass):
    """Repeat the edges of a triangle at the worst normalized mass per field."""
    h, tau = 2., 1.
    edges = ((.5, .5, 0.), (0., .5, .5), (.5, 0., .5))
    a = sqrt(mass/count)
    roots = [h]*3
    score = 0.
    for _ in range(count):
        for weights in edges:
            _, s, roots = step(a, roots, weights, tau)
            score += s
    joint_score = 3*solve(sqrt(mass), h, tau)[1]
    if count <= 16:
        lo, hi = joint([(a, w) for w in edges]*count, 3, h, tau)
        _require(lo-1e-10 <= joint_score <= hi+1e-10, "Balanced joint optimum")
    return score/joint_score


def check():
    certificate = constant.check()
    gamma = certificate["ratio"]
    mass = float(certificate["normalized_mass"][0])
    rng = Random(SEED)
    tests, strict = 512, 0
    for trial in range(tests):
        tau = rng.uniform(.2, 3.)
        h = tau*(rng.uniform(.5, 6.) if trial % 4 == 3 else 2.)
        p = rng.randint(2, 7)
        offers = []
        for j in range(rng.randint(1, 24)):
            weights = [0.]*p
            degree = (rng.randint(1, 2), 2, rng.randint(1, p))[trial % 3]
            for i in rng.sample(range(p), degree):
                weights[i] = rng.uniform(.1, 1.) if trial % 3 == 2 else 1.
            offers.append((rng.uniform(0., 8.) if j else 0., [w/sum(weights) for w in weights]))
        strict += audit(offers, p, h, tau, gamma) > 1e-8
    _require(0 < strict < tests, "Projection coverage")
    ratios = [cycle(k, mass) for k in (1, 16, 256, 4096)]
    _require(all(x > y for x, y in zip(ratios, ratios[1:]))
             and gamma < ratios[-1] < gamma+1e-5, "Connected limit")
    return dict(seed=SEED, lists=tests, strict_projection=strict,
                interval=certificate["interval"], triangle_blocks=[1, 16, 256, 4096],
                triangle_ratios=[round(v, 10) for v in ratios])


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
