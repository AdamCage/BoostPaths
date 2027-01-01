"""Exact rational certificate for the sharp ratio in constant.md. No third-party imports."""
from fractions import Fraction as F
import json


Y = ("6.738302575997333682", "6.738302575997333683")
X = ("6.2657180893556852946917983", "6.2657180893556852956222647")
MASS = ("54.60598757356302104", "54.60598757356302106")
RATIO = ("0.9903472644261834100", "0.9903472644261834101")
TERMS = 56


def _require(ok, name):
    if not ok:
        raise ArithmeticError(name)


def _product(*factors):
    """Multiply integer polynomials in ascending powers."""
    out = [1]
    for factor in factors:
        new = [0]*(len(out)+len(factor)-1)
        for i, a in enumerate(out):
            for j, b in enumerate(factor):
                new[i+j] += a*b
        out = new
    return out


def _signs():
    a = [4, 0, 0, 4, 3]
    b = [4, 0, 0, 1]
    left = _product([0, 0, 1], a, a, a)
    right = _product([27], [1, 2, 1], b, b, b, b)
    p = [u-v for u, v in zip(left, right, strict=True)]
    _require(p[14] == 0 and min(p[12:14]) > 0 and max(p[:12]) < 0, "One sign change")


def _B(x):
    z = (x-2)/(x+2)
    _require(0 < z < 1, "Log series domain")
    partial = sum(z**(2*i+1)/(2*i+1) for i in range(TERMS))
    tail = z**(2*TERMS+1)/((2*TERMS+1)*(1-z*z))
    lower = x*x-4+4*(x-2)+4*partial
    return lower, lower+4*tail


def _G(y):
    return (y*y-4)*(1+1/y)**2


def _H(x, y):
    return (y*y-8/y)*(1+1/y)-(x*x+2*x-8)*(1+1/x)


def _slope(x, y):
    return x*(y+1)/(y*(x+1))


def check():
    _signs()
    a, b = map(F, X)
    c, d = map(F, Y)
    _require(2 < a < b and 2 < c < d, "Ordered brackets")
    _require(_B(a)[1] < _G(c) and _B(b)[0] > _G(d), "Inverse brackets")
    _require(_H(a, c) < 0 < _H(b, d), "Derivative signs")
    _require(F(MASS[0]) < _G(c) < _G(d) < F(MASS[1]), "Mass")
    _require(F(RATIO[0]) < _slope(a, d) < _slope(b, c) < F(RATIO[1]), "Ratio")
    # Keep certified decimal endpoints as strings. Only the preview is binary64.
    return dict(x=list(X), y=list(Y), normalized_mass=list(MASS), interval=list(RATIO),
                ratio=float((F(RATIO[0])+F(RATIO[1]))/2), series_terms=TERMS)


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
