"""Numerical checks of equations (2)–(6) and the frozen-gradient certificate."""
import json
from math import hypot, log, sqrt
from random import Random

SEED = 255013
TOL = 1e-10


def _require(ok, condition):
    if not ok:
        raise ArithmeticError(condition)


def solve(a, energy, tau):
    """Return magnitude and value via Newton iteration from below, independent of JIT."""
    r = max(0., a - tau)
    if energy > 0.:
        # The left side of (3) is increasing and concave on the positive ray.
        for _ in range(80):
            radius = sqrt(energy + r*r)
            gap = a - r - tau*r/radius
            if abs(gap) <= 1e-14 * (1. + a):
                break
            r += gap/(1. + tau*energy/radius**3)
        else:
            raise ArithmeticError("Newton residual")
    root = sqrt(energy)
    norm = hypot(root, r)
    value = r*r + (2*tau*root*(1. - root/norm) if norm else 0.)
    direct = r*(2*a-r) - 2*tau*(norm-root)
    _require(abs(value-direct) <= TOL*(1.+a*a), "Profile identity (4)")
    return r, value


def _path(offers, tau):
    history = score = error = refinement = 0.
    for j, a in enumerate(offers):
        r, value = solve(a, history, tau)
        score += value
        error += (a-r)**2
        history += r*r
        if j == 0:
            first = history
        elif history:
            refinement += tau*tau*r*r/history
    mass = sum(a*a for a in offers)
    budget = (len(offers)-1)*tau*tau
    lower = max(0., sqrt(max(0., mass-budget))-tau)**2
    upper = max(0., sqrt(mass)-tau)**2
    _require(abs(mass-score-2*tau*sqrt(history)-error) < TOL, "Telescoping (6)")
    _require(lower-TOL <= score <= upper+TOL and upper-score <= budget+TOL, "Envelope (5)")
    if first:
        _require(upper-score <= refinement+TOL and refinement <= tau*tau*log(history/first)+TOL,
                 "Established field bound")
    return score, lower, upper


def _certificate(rng):
    """Compare six fixed splits on three parents, including the choice to stop."""
    h = [rng.uniform(.05, .25) for _ in range(24)]
    g = [rng.uniform(-1., 1.) for _ in h]
    scale = 10**rng.uniform(-4., 0.)
    delta = [scale*rng.uniform(-1., 1.) for _ in h]
    eps = sqrt(sum(x*x/w for x, w in zip(delta, h)))
    tau, reg = rng.uniform(0., 2.), rng.uniform(.1, 4.)
    before, after, radius = [0.], [0.], [0.]
    for c in range(6):
        old, new, rho = [], [], 0.
        for i in range(0, 24, 8):
            rows = range(i, i+8)
            right = set(rng.sample(rows, rng.randint(1, 7)))
            q = sum(h[t] for t in right)/sum(h[t] for t in rows)
            bit = [(t in right)-q for t in rows]
            d = reg + sum(h[t]*u*u for t, u in zip(rows, bit))
            rho = max(rho, sqrt((d-reg)/d))
            old.append(sum(g[t]*u for t, u in zip(rows, bit))/sqrt(d))
            new.append(sum((g[t]+delta[t])*u for t, u in zip(rows, bit))/sqrt(d))
        energy = rng.uniform(0., 10.) if c % 2 else 0.
        before.append(sqrt(solve(hypot(*old), energy, tau)[1]))
        after.append(sqrt(solve(hypot(*new), energy, tau)[1]))
        radius.append(rho*eps)
        _require(abs(before[-1]-after[-1]) <= radius[-1]+TOL, "Score displacement")
    winner = before.index(max(before))
    rest = [j for j in range(len(before)) if j != winner]
    safe = all(before[winner]-before[j] > radius[winner]+radius[j] for j in rest)
    _require(not safe or all(after[winner] > after[j] for j in rest), "Winner certificate")
    return safe


def check():
    rng = Random(SEED)
    paths, trials = 2048, 512
    for j in range(paths):
        k = rng.randint(1, 16)
        tau = rng.uniform(0., 3.) if j % 8 else 0.
        offers = [rng.uniform(0., 5.) for _ in range(k)]
        _path(offers, tau)
        total = hypot(*offers)
        small = min(tau, total/sqrt(k))
        worst = [small]*(k-1) + [sqrt(max(0., total**2-(k-1)*small**2))]
        score, lower, _ = _path(worst, tau)
        _require(abs(score-lower) < TOL, "Lower endpoint")
        score, _, upper = _path([total]+[0.]*(k-1), tau)
        _require(abs(score-upper) < TOL, "Upper endpoint")
    safe = sum(_certificate(rng) for _ in range(trials))
    _require(0 < safe < trials, "Certificate coverage")
    return dict(seed=SEED, paths=paths, endpoints=2*paths, perturbations=trials,
                certified=safe, tolerance=TOL)


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
