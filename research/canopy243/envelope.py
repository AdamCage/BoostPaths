"""Sharp compression bounds for binary Newton partitions. Standard library only.

Masses sum to one. All scores are divided by the total Hessian.
The binary menu includes every nontrivial subset and its complement.
"""
from itertools import accumulate, combinations, product
from math import exp, fsum, isclose, isfinite, log, sqrt, tanh


def _check(masses, rho):
    if (len(masses)<2 or not isfinite(rho) or rho<0 or
            not all(isfinite(x) and x>0 for x in masses)
            or not isclose(fsum(masses),1.,rel_tol=0.,abs_tol=1.e-12)):
        raise ValueError("Nonnegative ridge and positive masses summing to one required")


def _f(x,rho):
    return sqrt((rho+x)*(1.+rho-x)/(1.+2.*rho))


def extremal(masses, rho, mu, cap):
    """Given the order of the cell means, return the maximal energy and a witness."""
    _check(masses,rho)
    if not (isfinite(mu) and isfinite(cap)) or cap < mu*mu/(1.+rho):
        raise ValueError("Cap below the constant score or nonfinite parameters")
    d = 1.+2.*rho
    # More stable than subtracting two nearly equal scores.
    root = sqrt((cap-mu*mu/(1.+rho))+mu*mu*rho/((1.+rho)*d))
    bias = mu*rho/d
    corners = [0.]+[root*_f(x,rho)+bias*(2.*x-1.) for x in accumulate(masses[:-1])]+[0.]
    means = [mu-(b-a)/p for a,b,p in zip(corners[:-1],corners[1:],masses,strict=True)]
    return fsum(p*(v-mu)**2 for p,v in zip(masses,means,strict=True)),means


def _z(x,rho):
    return log(x+rho)-log(1.-x+rho)


def _gap(a,b,rho):
    # tanh((z(b)-z(a))/4) without subtracting nearly equal log odds.
    return (b-a)*(1.+2.*rho)/(sqrt((b+rho)*(1.-a+rho))+sqrt((a+rho)*(1.-b+rho)))**2


def _mesh(k, alpha, rho, start):
    """Place equal log-odds gaps after pinning the necessary boundary cells."""
    lo,hi = start,k-1
    knots = [0.]*(k+1)
    knots[-1] = 1.
    knots[lo],knots[hi] = lo*alpha,1.-alpha
    if alpha==1./k:
        return [i/k for i in range(k+1)]
    while hi-lo>1:
        a,b = knots[lo],knots[hi]
        left = _z(a+alpha,rho)-_z(a,rho)
        right = _z(b,rho)-_z(b-alpha,rho)
        step = (_z(b,rho)-_z(a,rho))/(hi-lo)
        if max(left,right)<=step:
            for j in range(lo+1,hi):
                z = _z(a,rho)+step*(j-lo)
                knots[j] = (1.+2.*rho)/(1.+exp(-z))-rho
            break
        if left>=right:
            lo += 1
            knots[lo] = a+alpha
        else:
            hi -= 1
            knots[hi] = b-alpha
    return knots


def sharp(k, alpha, rho=0., centered=False):
    """Return max E/M, ordered masses and means for a suitable cap with M=1.

    centered=True fixes mu=0. Otherwise the ridge extremizer makes even
    its best split tie the parent. Rounding can affect these exact ties.
    """
    if (type(k) is not int or k<2 or not 0.<alpha<=1./k
            or not isfinite(rho) or rho<0.):
        raise ValueError("Require k>=2, 0<alpha<=1/k and finite nonnegative ridge")
    if 1.-alpha==1. or 1.+rho-alpha==1.+rho or not isfinite(rho*(1.+rho)):
        raise ArithmeticError("Minimum mass or ridge not resolved at machine precision")
    d = 1.+2.*rho
    if centered or rho==0.:
        knots = _mesh(k,alpha,rho,1)
        p,q = knots[1],1.-knots[-2]
        bound = (1.+rho*(1.+rho)*(1./p+1./q))/d
        bound += fsum(_gap(knots[j-1],knots[j],rho) for j in range(2,k))
        mu,cap = 0.,1.
    else:
        knots = _mesh(k,alpha,rho,0)
        bound = 1./_gap(knots[-2],1.,rho)-d
        bound += fsum(_gap(knots[j-1],knots[j],rho) for j in range(1,k))
        mu = sqrt((1.+rho)*d/rho)
        cap = mu*mu/(1.+rho)
    masses = [b-a for a,b in zip(knots[:-1],knots[1:],strict=True)]
    if min(masses)<=0. or min(masses)<alpha-1.e-12:
        raise ArithmeticError("Unresolved minimum mass at machine precision")
    energy,witness = extremal(masses,rho,mu,cap)
    if not isclose(energy,bound,rel_tol=2.e-10,abs_tol=2.e-10):
        raise ArithmeticError("Loss of precision in sharp bound")
    return bound,masses,witness


def evaluate(p, y, rho):
    """Recover mean, energy and best score by exhaustive subset enumeration."""
    _check(p,rho)
    g = [a*v for a,v in zip(p,y,strict=True)]
    mu = fsum(g)
    e = fsum(a*(v-mu)**2 for a,v in zip(p,y,strict=True))
    best = -float("inf")
    for mask in range(1,1<<(len(p)-1)):
        indices = [i for i in range(len(p)-1) if mask>>i&1]
        t,s = fsum(p[i] for i in indices),fsum(g[i] for i in indices)
        best = max(best,s*s/(t+rho)+(mu-s)**2/(1.-t+rho))
    return mu,e,best


def verify():
    orders,sets,checks = 0,0,0
    for k,rho,centered in product(range(2,8),(0.,.0001,.01,.1,1.,10.),(False,True)):
        for alpha in (1./20,1./10,1./k):
            bound,p,y = sharp(k,alpha,rho,centered)
            mu,e,best = evaluate(p,y,rho)
            expected = 1.+mu*mu/(1.+2.*rho)
            if (not isclose(e,bound,rel_tol=1.e-9) or not isclose(best,expected,rel_tol=1.e-10)
                    or min(p)<alpha-1.e-11 or any(b<a-1.e-10 for a,b in zip(y,y[1:]))):
                raise ValueError("Infeasible witness")
            sets += (1<<(k-1))-1
            checks += 1
            if alpha==1./20:
                cap = 1. if rho==0. or centered else mu*mu/(1.+rho)
                for cuts in combinations(range(1,20),k-1):
                    edges = (0,*cuts,20)
                    masses = [(b-a)/20 for a,b in zip(edges,edges[1:])]
                    value,_ = extremal(masses,rho,mu,cap)
                    if value>bound+1.e-8*max(1.,bound):
                        raise ValueError("Competitor beat sharp bound")
                    orders += 1
    return checks,sets,orders


if __name__=="__main__":
    print("Witnesses, binary cuts, grid orders",verify())
    for a in (.25,.1,.05,.01):
        for r in (0.,.01,.1):
            print(a,r,*(round(sharp(4,a,r,c)[0],6) for c in (True,False)))
