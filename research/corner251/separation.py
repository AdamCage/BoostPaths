"""Finite witnesses for separation of winner distributions. No model fits.

The displayed lower bound uses the weaker closed-form union bound.
See theory.md for the argument and the distinction from a fixed grid.
"""
from math import exp,expm1,log,log1p,sqrt


def three(n):
    """Two exceptional rows, two balanced classes of n, three candidates."""
    if type(n) is not int or n<5:
        raise ValueError("Expected balanced classes of size at least 5")
    size = 2*n
    tau = sqrt(3*size*n/(n+1))
    w = 1-2*(1-1/(size*tau))/size
    d = -expm1((n-1)*log1p(-1/(size*n)))
    return dict(rows=size,ray=w,dirichlet=d,separation=w-d,bound=1-3/size)


def fixed():
    return [three(n) for n in (5,10,50,500,5000)]


def example(m):
    if type(m) is not int or m<64:
        raise ValueError("Expected at least 64 groups")
    n = m*m
    z = sqrt(24*log(m)/m)
    t = z/sqrt(2*n)
    p = 1/m
    tau = sqrt(6*n*n/(n+1))
    w = min(1.,2*n*t/(tau*(1-p)))
    tail = 2/(m*m)
    return dict(groups=m,rows=2*n,ray=w,dirichlet=1-tail,separation=max(0.,1-tail-w))


def chernoff(n,p,t):
    """Union bound for two classes, with reciprocal group count p."""
    kl = -p*log1p(t/p)-(1-p)*log1p(-t/(1-p))
    return min(1.,(2/p)*exp(-n*kl))


def witnesses():
    return [example(m) for m in (64,256,1024,4096,65536)]


if __name__=="__main__":
    for row in fixed()+witnesses():
        print(row)
