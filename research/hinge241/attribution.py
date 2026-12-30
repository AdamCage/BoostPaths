"""Exact product-law checks for the two X sensitivities of Y's Shapley value.

Run with python -BS research/hinge241/attribution.py. The last reference
count (None) denotes the population background. No training or data files.
"""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import permutations, product
from math import comb, prod


REFERENCES = (1, 2, 4, 11, None)


def _equal(left, right, context):
    if left != right:
        raise ValueError((context, left, right))


def _law(*counts):
    return {x: prod(Q(n[i], sum(n)) for i, n in zip(x, counts, strict=True))
            for x in product(*(range(len(n)) for n in counts))}


def _game(law, f):
    """Direct marginal contributions of Y (index 1), in all player orders."""
    orders = list(permutations(range(len(next(iter(law))))))
    values = {}
    for x, z in product(law, repeat=2):
        total = 0
        for order in orders:
            row = list(z)
            for i in order:
                if i == 1:
                    before = f[tuple(row)]
                    row[1] = x[1]
                    total += f[tuple(row)] - before
                    break
                row[i] = x[i]
        values[x, z] = Q(total, len(orders))
    return values


def _moments(law, game, q):
    """Integrate all targets and ordered reference tuples with replacement.

    The first conditioning key omits X of the target alone. The second
    omits X from every row. Each numerator is E[phi^2] - E[E[phi|key]^2].
    """
    means = [defaultdict(Q), defaultdict(Q)]
    masses = [defaultdict(Q), defaultdict(Q)]
    second = first = Q(0)
    for x in law:
        for refs in product(law, repeat=q or 0):
            p = law[x] * prod(law[z] for z in refs)
            if q is None:
                value = sum(law[z]*game[x, z] for z in law)
            else:
                value = sum(game[x, z] for z in refs) / q
            first += p*value
            second += p*value**2
            keys = (x[1:], refs), (x[1:], tuple(z[1:] for z in refs))
            for i, key in enumerate(keys):
                means[i][key] += p*value
                masses[i][key] += p
    _equal(first, 0, ("mean attribution", q))
    return (second, *(second - sum(total**2 / masses[i][k] for k, total in means[i].items())
                      for i in range(2)))


def _average(one, population, q):
    # Each conditional expectation is itself an average of iid terms
    # given the target. Interpolate raw moments, never their ratios.
    if q is None:
        return population
    return tuple(b + (a-b)/q for a, b in zip(one, population, strict=True))


def _spectrum(law, f):
    """Recover every ANOVA component pointwise by centering each coordinate."""
    d = len(next(iter(law)))
    spectrum = {}
    for s in range(1 << d):
        values = f.copy()
        for i in range(d):
            mass, total = defaultdict(Q), defaultdict(Q)
            keys = {x: x[:i] + x[i+1:] for x in law}
            for x, p in law.items():
                mass[keys[x]] += p
                total[keys[x]] += p*values[x]
            avg = {x: total[k]/mass[k] for x, k in keys.items()}
            values = {x: values[x]-avg[x] for x in law} if s & (1 << i) else avg
        spectrum[s] = sum(p*values[x]**2 for x, p in law.items())
    _equal(sum(spectrum.values()), sum(p*f[x]**2 for x, p in law.items()), "Parseval")
    return spectrum


def _weights(m, q):
    """Total second moment and the part involving X of the target."""
    if q is None:
        return Q(1, m*m), Q(1, m*m)
    d = sum(Q(1, comb(m-1, i)) for i in range(m))
    return (q-1+2*d)/(q*m*m), (q-1+d)/(q*m*m)


def _spectral_moments(spectrum, q):
    total = target = all_x = Q(0)
    for s, power in spectrum.items():
        if s & 2:
            b, prime = _weights(s.bit_count(), q)
            total += b*power
            if s & 1:
                target += prime*power
                all_x += b*power
    return total, target, all_x


def _bounds(lower, q):
    c = Q(1, 4) if q is None else Q(q+3, 4*(q+1))
    denominator = 1-lower+c*lower
    return lower/(4*denominator), c*lower/denominator


def _check_case(name, law, f, lower, *, attain=False, triple=False):
    spectrum = _spectrum(law, f)
    if triple and not spectrum[7] > 0:
        raise ValueError((name, "missing three-player component"))
    total_y = sum(v for s, v in spectrum.items() if s & 2)
    both = sum(v for s, v in spectrum.items() if s & 3 == 3)
    if not total_y > 0 or not lower <= both/total_y <= 1-lower:
        raise ValueError((name, "interaction share", both, total_y))
    if attain:
        _equal(both/total_y, lower, (name, "lower spectral endpoint"))
    game = _game(law, f)
    one = _moments(law, game, 1)
    population = _moments(law, game, None)
    ratios = {}
    for q in REFERENCES:
        actual = _average(one, population, q)
        if q == 2:
            _equal(actual, _moments(law, game, 2), (name, "two reference enumeration"))
        _equal(actual, _spectral_moments(spectrum, q), (name, "spectrum", q))
        total, obj, joint = actual
        if not 0 <= obj <= joint <= total or total <= 0:
            raise ValueError((name, "invalid moments", q, actual))
        ratios[q] = obj/total, joint/total
        bounds = _bounds(lower, q)
        if obj/total < bounds[0] or joint/total < bounds[1]:
            raise ValueError((name, "bound", q, ratios[q], bounds))
        if attain:
            _equal(ratios[q], bounds, (name, "attainment", q))
    return both/total_y, ratios


def _check_orders():
    """The two affine endpoint inequalities for the target-only bound."""
    for m in range(1, 65):
        for q in REFERENCES:
            b, _ = _weights(m, q)
            next_b, prime = _weights(m+1, q)
            c = Q(1, 4) if q is None else Q(q+3, 4*(q+1))
            if next_b < c*b or b > 4*prime or b+next_b > 4*(1+c)*prime:
                raise ValueError(("weight inequality", m, q))
            if m == 1:
                _equal((next_b, b), (c*b, 4*prime), ("sharp weights", q))


def verify():
    _check_orders()
    # Balanced hinge, two opposite orientations of the same cut pair.
    fair = _law((1, 1), (1, 1, 1))
    a = {(x, y): int(y > x) for x, y in fair}
    b = {(x, y): int(y > 1-x) for x, y in fair}
    lower = Q(1, 4)
    _, ratios = _check_case("forward", fair, a, lower, attain=True)
    _check_case("reverse", fair, b, lower, attain=True)
    _equal(ratios[1], (Q(1, 14), Q(1, 7)), "single reference")
    _equal(ratios[4], (Q(5, 67), Q(7, 67)), "four references")
    _equal(ratios[None], (Q(1, 13), Q(1, 13)), "population")
    for sign, expected in ((1, 0), (-1, 1)):
        f = {x: a[x]+sign*b[x] for x in fair}
        share, parts = _check_case(("combine", sign), fair, f, Q(0))
        _equal(share, expected, ("combined ANOVA", sign))
        for q, (target, joint) in parts.items():
            _equal(joint, expected, ("combined all X", sign, q))
            _equal(target, expected*_weights(2, q)[1]/_weights(2, q)[0],
                   ("combined target X", sign, q))

    # pi=1/3, p0=1/2, p1=3/11, rho^2=3/8. The eigenvalues are 1/6 and 5/6.
    skew = _law((2, 1), (11, 5, 6))
    for delta, expected in (((12, 11), Q(1, 6)), ((4, -11), Q(5, 6))):
        f = {(x, y): 3*x+delta[x]*int(y > x) for x, y in skew}
        share, _ = _check_case(delta, skew, f, Q(1, 6), attain=expected == Q(1, 6))
        _equal(share, expected, ("skew endpoint", delta))

    # An additional independent context changes both branch amplitudes.
    law = _law((2, 1), (11, 5, 6), (3, 2))
    f = {(x, y, z): 2*x-3*z + int(y > x)*((12-x)+(1-9*x)*(5*z-2))
         for x, y, z in law}
    _check_case("hinge with context", law, f, Q(1, 6), triple=True)
    return ratios


if __name__ == "__main__":
    for q, (target, joint) in verify().items():
        print("q", q or "population", "target X", target, "all X", joint)
