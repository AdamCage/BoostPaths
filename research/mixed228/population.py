"""Population calculation for 228. No fitted models, files or random draws."""
from collections import defaultdict
from itertools import product
from math import fsum, isclose, log, prod, tanh


def _entropy(r):
    """Binary entropy in nats, given the mean of a signed response."""
    return -fsum(q*log(q) for q in ((1+r)/2, (1-r)/2))


def _check(x, y):
    if not isclose(x, y, abs_tol=2e-12, rel_tol=0.):
        raise AssertionError((x, y))


def _risk(cells):
    return fsum(w*_entropy(sr/w) for w, sr in cells.values())


def _enumerate(c, first):
    # P(Z_j=1). The three choices of first give p = 15/32, 1/2, 17/32.
    chance = (first, .75, .75, .75)
    signs = (-1, 1)
    fav = 1 if first >= .5 else -1
    mass, bayes, pu = [], [], []
    moments = [[] for _ in range(14)]
    without_u, without_expert = defaultdict(lambda: [0., 0.]), defaultdict(lambda: [0., 0.])
    correct, swapped = defaultdict(list), defaultdict(list)
    for z in product(signs, repeat=4):
        u = prod(z)
        weight = prod(q if s > 0 else 1-q for q, s in zip(chance, z))/1024
        for v, w, *x in product(signs, repeat=10):
            active = v if u > 0 else w
            retained = v if fav > 0 else w
            f = 1.4*active + c*x[0] + .35*sum(x[1:])
            r = tanh(f/2)
            mass.append(weight)
            pu.append(weight*(u > 0))
            bayes.append(weight*_entropy(r))
            for col, sign in zip(moments, (*z, v, w, *x), strict=True):
                col.append(weight*sign*r)
            for group, key in ((without_u, (v,w,*x)), (without_expert, (u,retained,*x))):
                group[key][0] += weight
                group[key][1] += weight*r
            if v != w:
                correct[u].append((weight, weight*v*r))
            if x[0] != retained:
                swapped[u*fav].append((weight, weight*x[0]*r))

    def conditional(group, s):
        weights, numerators = zip(*group[s])
        _check(fsum(weights), (p if s*(fav if group is swapped else 1) > 0 else 1-p)/2)
        return fsum(numerators)/fsum(weights)

    _check(fsum(mass), 1.)
    p = fsum(pu)
    h = fsum(bayes)
    return (p, tuple(map(fsum, moments)), h, _risk(without_u)-h, _risk(without_expert)-h,
            conditional(correct, 1), conditional(correct, -1),
            conditional(swapped, 1), conditional(swapped, -1))


def check_population():
    # Independent benchmarks below use just the eight additive signs and
    # integrate over the active expert analytically by sign symmetry.
    for name, c, target in (
            ("mixed", .35, (.527030707694, .108876096373, .108876096373, .476451049082,
                            .083191599923, .083491908833, .078273664531)),
            ("dominant", 1.65, (.384290354954, .489229496234, .093159184511, .408617689483,
                                .058660415777, .058867940932, .055188694623))):
        means = {}
        for x in product((-1, 1), repeat=8):
            d = c*x[0] + .35*sum(x[1:])
            means[x] = (tanh((d+1.4)/2), tanh((d-1.4)/2))
        k = fsum(t for t, _ in means.values())/256
        d0, d1 = (fsum(x[i]*t for x, (t, _) in means.items())/256 for i in (0, 1))
        full = fsum(_entropy(t) for t, _ in means.values())/256
        hidden = fsum(_entropy((t+s)/2) for t, s in means.values())/256 - full
        for estimate, expected in zip((k,d0,d1,full), target[:4], strict=True):
            _check(estimate, expected)
        for first, p in ((.25, 15/32), (.5, .5), (.75, 17/32)):
            prob, marginal, h, gap, missing, plus, minus, chosen, other = _enumerate(c, first)
            _check(prob, p)
            _check(h, full)
            expected = (0.,)*4 + (p*k, (1-p)*k, d0) + (d1,)*7
            for actual, ref in zip(marginal, expected, strict=True):
                _check(actual, ref)
            _check(gap, (fsum(_entropy(p*t+(1-p)*s) for t,s in means.values())/256 - full)/2)
            _check(missing, min(p, 1-p)*hidden)
            _check(gap, target[5 if p == .5 else 4])
            _check(missing, target[5 if p == .5 else 6])
            _check(plus, k)
            _check(minus, -k)
            _check(chosen, d0-k)
            _check(other, d0)
            if not (d1 < min(marginal[4:6]) and
                    (d0 < min(marginal[4:6]) if name == "mixed" else d0 > max(marginal[4:6]))):
                raise AssertionError((name, p, marginal))
            print(f"{name} p={p:.5f} V={marginal[4]:.9f} W={marginal[5]:.9f} "
                  f"X1={d0:.9f} X2={d1:.9f} Bayes={h:.9f} no_U=+{gap:.9f} "
                  f"missing_expert=+{missing:.9f} AR_wrong=({chosen:.9f},{other:.9f})")


if __name__ == "__main__":
    check_population()
