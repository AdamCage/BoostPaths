"""Independent finite-law checks for the dictionary covariance inequality."""
from itertools import product
from math import comb, fsum, isclose, tanh


def agree(a, b):
    if not isclose(a, b, abs_tol=2e-14, rel_tol=2e-14):
        raise AssertionError((a, b))


def law(j, u):
    # Condition on C and V != W. Integrate both remaining fair signs
    # and both possible outcomes, rather than substituting mean labels.
    for x, v, r in product((-1, 1), repeat=3):
        m = tanh((.35*(2*j-7) + 1.65*x + 1.4*u*v)/2)
        yield (1+r*m)/8, x, v, r


def moments(j, u, t):
    terms = list(law(j, u))
    agree(fsum(w for w, *_ in terms), 1)
    mu = fsum(w*v*(r-t*x) for w,x,v,r in terms)
    var = fsum(w*(v*(r-t*x)-mu)**2 for w,x,v,r in terms)
    return mu, var


def check_covariance():
    slopes = [fsum(w*x*r for w,x,_,r in law(j, 1)) for j in range(8)]
    d = fsum(comb(7,j)*x for j,x in enumerate(slopes))/128
    agree(d, .48922949623387885)
    agree(min(slopes), .33918165078629403)
    agree(max(slopes), .5127041489957043)
    cells = list(product(range(8), (-1, 1)))
    for t in (d, .25, 2*min(slopes), 1., -d):
        changes = []
        for j,u in cells:
            ref, var0 = moments(j,u,0.)
            mu, var = moments(j,u,t)
            agree(mu, ref)
            agree(var0-var, 2*t*slopes[j]-t*t)
            changes.append(var0-var)
        if t==d:
            agree(min(changes), .09252983630665321)
            agree(max(changes), .262314485075121)
            print(f"229 variance reduction over all 16 cells [{min(changes):.9f}, {max(changes):.9f}]")
        if t==1. and not min(changes)<0<max(changes):
            raise AssertionError("excessive correction should fail in some cells")
        # A redundant, centered dictionary with a nontrivial null space.
        h = [(u, 2*j-7, u*(2*j-7), u) for j,u in cells]
        for c in product((-1, 0, 1), repeat=4):
            q = [fsum(x*y for x,y in zip(row,c,strict=True))**2 for row in h]
            delta = fsum(x*y for x,y in zip(q,changes,strict=True))
            if delta < (2*t*(min(slopes) if t>=0 else max(slopes))-t*t)*fsum(q)-1.e-11:
                raise AssertionError((t,c,delta))
            if t==d and (delta>0) != bool(fsum(q)):
                raise AssertionError((c,delta))


if __name__ == "__main__":
    check_covariance()
