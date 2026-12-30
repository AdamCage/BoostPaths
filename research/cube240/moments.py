"""Exact finite checks of the random-reference identity. No training or data files."""
from fractions import Fraction as Q
from itertools import product
from math import comb, factorial


def weight(m, q):
    """Second-moment coefficient for interaction order m and q independent references."""
    a = sum(Q(2, m*comb(m-1,k)) for k in range(m))
    return (a+Q(q-1, m))/q


def product_law(rows):
    """Probability masses proportional to positive integer counts per category."""
    law = {():Q(1)}
    for counts in rows:
        law = {x+(i,): p*Q(n,sum(counts)) for x,p in law.items() for i,n in enumerate(counts)}
    return law


def conditional_spectrum(law, f):
    """Möbius inversion of E[E(f|X_S)^2] under a product distribution."""
    d = len(next(iter(law)))
    values = []
    for s in range(1<<d):
        masses, sums = {}, {}
        for x, p in law.items():
            key = tuple(x[i] for i in range(d) if s>>i&1)
            masses[key] = masses.get(key, 0)+p
            sums[key] = sums.get(key, 0)+p*f[x]
        square = sum(a*a/masses[key] for key,a in sums.items())
        values.append(square-sum(v for i,v in enumerate(values) if i&s==i))
    return values


def shapley(x, z, f):
    """Enumerate all coalitions, without using any structure of f."""
    d = len(x)
    val = [f[tuple(x[i] if s>>i&1 else z[i] for i in range(d))] for s in range(1<<d)]
    phi = [0]*d
    for s, base in enumerate(val):
        k = s.bit_count()
        if k==d:
            continue
        count = factorial(k)*factorial(d-1-k)
        for i in range(d):
            if not s>>i&1:
                phi[i] += count*(val[s|1<<i]-base)
    return [Q(n,factorial(d)) for n in phi]


def direct(law, f):
    """For each x, integrate the exact coalition game over z, retaining first and second moments."""
    d = len(next(iter(law)))
    result = {}
    for x in law:
        means, squares = [Q(0)]*d, [Q(0)]*d
        for z, p in law.items():
            for i, a in enumerate(shapley(x,z,f)):
                means[i] += p*a
                squares[i] += p*a*a
        result[x] = means, squares
    return result


def compare(law, f):
    spectrum = conditional_spectrum(law,f)
    moments = direct(law,f)
    d = len(next(iter(law)))
    total = {}
    for q in (1,2,4,11):
        total[q] = Q(0)
        for i in range(d):
            lhs = sum(law[x]*(seconds[i]+(q-1)*means[i]**2)/q
                      for x,(means,seconds) in moments.items())
            rhs = sum(weight(s.bit_count(),q)*v/s.bit_count()
                      for s,v in enumerate(spectrum) if s>>i&1)
            if lhs != rhs:
                raise ValueError((q,i,lhs,rhs))
            total[q] += lhs
    return total


def check_pairs():
    """Check pure parities at one target, then every target for a correlated law."""
    for d in range(1,7):
        law = product_law([(1,1)]*d)
        # One pure parity. The analytic value of each population attribution is f(x)/d.
        f = {x:(-1)**sum(x) for x in law}
        x = (0,)*d
        single = {z:shapley(x,z,f) for z in law}
        noise = Q(0)
        for z, p in law.items():
            flipped = tuple(1-j for j in z)
            a, b = single[z], single[flipped]
            if any(u*v for u,v in zip(a,b)):
                raise ValueError("Overlapping contributions")
            noise += p*sum(((u+v)/2-Q(1,d))**2 for u,v in zip(a,b))
        if noise!=weight(d,1)/2-Q(1,d) or (noise==Q(1,2))!=(d in (2,3)):
            raise ValueError("Complementary pair error")
    # Arbitrary nonadditive function and non-product complement-symmetric law.
    points = list(product((0,1),repeat=3))
    f = {z:j**2-3*j+(-1)**j for j,z in enumerate(points)}
    law = {x:Q(1 if sum(x) in (1,2) else 5,16) for x in points}
    for x in points:
        phi = {z:shapley(x,z,f) for z in points}
        def pair(a,b):
            return [(u+v)/2 for u,v in zip(phi[a],phi[b])]
        target = [sum(law[z]*phi[z][i] for z in points) for i in range(3)]
        def error(a,b):
            return sum((u-v)**2 for u,v in zip(pair(a,b),target))
        independent = sum(law[a]*law[b]*error(a,b) for a,b in product(points,repeat=2))
        matched = sum(law[a]*error(a,tuple(1-j for j in a)) for a in points)
        if independent-matched != sum(v*v for v in target)/2:
            raise ValueError("Pointwise reduction")


def verify():
    check_pairs()
    law = product_law([(1,4),(2,5,3),(7,2)])
    f = {(a,b,c): 3*a-b*b+9*c+5*a*b+7*b*c-13*a*b*c for a,b,c in law}
    compare(law,f)
    # Check the multi-reference average directly on all four-tuples of binary backgrounds.
    fair = product_law([(1,1)]*2)
    g = {(a,b):2*a-3*b+7*a*b for a,b in fair}
    exact = compare(fair,g)
    pairs = {x:[shapley(x,z,g) for z in fair] for x in fair}
    four = sum(sum(sum(u)**2 for u in zip(*seq))/16
               for x in fair for seq in product(pairs[x],repeat=4))/4**5
    if four!=exact[4]:
        raise ValueError("Four-reference enumeration")
    # A pure two-way interaction attains the upper bound for every q.
    equality = compare(fair,{(i,j):(-1)**(i+j) for i,j in fair})
    if any(v-Q(1,2)!=Q(3,2*q) for q,v in equality.items()):
        raise ValueError("Sharp upper bound")
    law = product_law([(1,1)]*4)
    r = {x:int(any(x)) for x in law}
    def neighbors(x):
        return [x[:i]+(1-v,)+x[i+1:] for i,v in enumerate(x)]
    v = {x:min(r[x], Q(r[x]+sum(r[z] for z in neighbors(x)),5)) for x in law}
    def energy(u):
        return Q(sum((u[x]-u[z])**2 for x in law for z in neighbors(x)),2)
    before, after = compare(law,r), compare(law,v)
    witness = energy(r),energy(v),before[1],after[1],before[4],after[4]
    expected = (4,Q(76,25),Q(7,64),Q(113,960),Q(215,4096),Q(19237,307200))
    if witness!=expected:
        raise ValueError(witness)
    if any(after[q]-before[q]!=Q(103*q-23,9600*q) for q in before):
        raise ValueError("Change in second moments")
    return witness


if __name__=="__main__":
    print("Exact before/after for energy, one reference and four references", *verify())
