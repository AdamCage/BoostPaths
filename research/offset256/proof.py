"""Reproduce the deterministic mathematical checks with the standard library."""
from itertools import product
import json
from math import hypot, log, log1p, sqrt
from random import Random

SEED = 256013


def _require(ok, name):
    if not ok:
        raise ArithmeticError(name)


def solve(a, u, tau):
    """Optimize by Newton iteration from below on the positive-root branch."""
    r = a*u/(u+tau)
    for _ in range(40):
        v = hypot(u, r)
        gap = a - r - tau*r/v
        if abs(gap) <= 1e-14*(1+a):
            return r, r*(2*a-r)-2*tau*(v-u)
        r += gap/(1+tau*u*u/v**3)
    raise ArithmeticError("Stationarity")


def envelope(mass, h, tau):
    lo, hi = h, sqrt(h*h+mass)
    for _ in range(60):
        x = (lo+hi)/2
        if x*x-h*h+4*tau*(x-h)+2*tau*tau*log(x/h) < mass:
            lo = x
        else:
            hi = x
    return x*x-h*h+2*tau*(x-h)


def path(offers, h, tau):
    mass = sum(a*a for a in offers)
    eps = 1e-10*(1+mass)
    u, score, raw = h, 0., 0.
    for a in offers:
        r, s = solve(a, u, tau)
        alpha = u/(u+tau)
        _require(alpha*a-eps <= r <= a+eps and alpha*a*a-eps <= s <= a*a+eps, "Retention")
        raw += r*(2*a-r)
        score += s
        u = hypot(u, r)
    _require(abs(raw-score-2*tau*(u-h)) <= eps, "Telescoping penalty")
    lower = envelope(mass, h, tau)
    joint = solve(sqrt(mass), h, tau)[1]
    bound = tau*tau*(2*log(u/h)-3+4*h/u-(h/u)**2)
    _require(lower-eps <= score <= joint+eps, "Sharp envelope")
    _require(joint-score <= bound+eps and bound <= (tau/(4*h))**2*score+eps, "Regret")
    return score, lower, joint


def games():
    """Compare every hybrid before and after grouped deployment encoding."""
    table = {0: (2, 1), 1: (3, 3), 2: (5, 0)}
    prior = 4.5/11

    def encode(row):
        c, x, d = row
        n, s = table.get(c, (0, 0))
        offset = log((s+10*prior)/(n-s+10*(1-prior))) - log(prior/(1-prior)) if n else 0.
        return (c, offset, log1p(n)), (x,), (d == 0, d == 1, d == 2)

    def hybrid(x, z, mask):
        return tuple(v if mask & (1 << i) else z[i] for i, v in enumerate(x))

    rows = list(product(range(4), (-1, 1), range(3)))
    for x, z, mask in product(rows, rows, range(8)):
        _require(encode(hybrid(x, z, mask)) == hybrid(encode(x), encode(z), mask), "Coalition")
    return len(rows)**2*8


def check():
    rng = Random(SEED)
    count = 2048
    for i in range(count):
        tau = rng.uniform(.1, 3.)
        h = tau*(2. if i % 2 else 10**rng.uniform(-1., 1.))
        path([rng.uniform(0., 5.) for _ in range(rng.randint(1, 32))], h, tau)
    # Equal gains approach the lower endpoint. One offer attains the upper.
    tau = .2*sqrt(2*log(25))
    h = 2*tau
    for mass in (0., .1, 1., 10., 100., 1000.):
        for k in (1, 16, 256, 4096):
            score, lower, joint = path([sqrt(mass/k)]*k, h, tau)
            if k == 1:
                _require(abs(score-joint) < 1e-10, "Upper endpoint")
        _require(abs(score-lower) <= 1e-4*(1+mass), "Lower endpoint limit")
    a = .001*tau
    r, score = solve(a, h, tau)
    _require(abs(r/a-2/3) < 1e-7 and abs(score/(a*a)-2/3) < 1e-7, "Sharp local factor")
    _require(solve(a*sqrt(2/3+.001), 1e4*tau, tau)[1] > score, "Sharp winner factor")
    return dict(seed=SEED, random_paths=count, endpoint_paths=24, max_equal_length=4096,
                coalition_checks=games())


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
