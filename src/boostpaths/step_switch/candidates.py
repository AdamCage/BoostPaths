"""Newton candidates on the eight cells induced by two experts and a selector."""
import numpy as np


def cells(a,b,u):
    return 4*(a>0).astype(np.int64)+2*(b>0).astype(np.int64)+(u>0).astype(np.int64)


def alternatives(g,h,a,b,u):
    """Return increments for all eight cells, including unobserved ones.

    The contrast is orthogonal in the training Hessian metric to every
    function of the two expert signs. Its value on agreements is zero.
    """
    g,h,a,b,u = (np.asarray(z,dtype=float) for z in (g,h,a,b,u))
    if (g.ndim!=1 or not g.size or any(v.shape!=g.shape for v in (h,a,b,u))
            or not np.isfinite(g).all() or not np.isfinite(h).all() or (h<=0).any()
            or any((np.abs(v)!=1).any() for v in (a,b,u))):
        raise ValueError("Expected finite gradients, positive curvatures and three sign vectors")
    ix = cells(a,b,u)
    grad = np.bincount(ix,weights=g,minlength=8)
    curv = np.bincount(ix,weights=h,minlength=8)
    bits = np.arange(8)
    x,y,z = [np.where(bits&bit,1.,-1.) for bit in (4,2,1)]

    def shrink(raw):
        return raw*(.24*min(1.,4./max(4.,float(np.max(np.abs(raw))))))

    def solve(groups):
        num = np.bincount(groups,weights=grad,minlength=4)
        den = np.bincount(groups,weights=curv,minlength=4)
        return shrink((num/(4.+den))[groups])

    pair = solve(bits//2)
    switch = solve(2*(z>0)+(np.where(z>0,x,y)>0))
    w = np.zeros(8)
    for sign in (-1,1):
        m = (x!=y)&(x==sign)
        mass = curv[m].sum()
        if mass>0:
            w[m] = sign*(z[m]-curv[m]@z[m]/mass)
    beta = (grad@w)/(4.+curv@(w*w))
    return dict(pair=pair,switch=switch,contrast=shrink(beta*w))
