"""Independent checks for winner integration and moment-constrained laws."""
from itertools import combinations
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
import pytest

from boostpaths.corner_paths.vote import integrate,lower,stability


def exhaustive(base,slope):
    """Enumerate *all* crossings of binary64 lines as exact rational numbers."""
    pairs = [(F(float(x)),F(float(y))) for x,y in zip(base,slope)]
    cuts = {F(0),F(1)}
    for (a,b),(x,y) in combinations(pairs,2):
        if b!=y and 0<(v:=(a-x)/(y-b))<1:
            cuts.add(v)
    out = [F(0)]*len(base)
    atoms = []
    for lo,hi in zip(sorted(cuts),sorted(cuts)[1:]):
        ix = min(range(len(base)),key=lambda i:pairs[i][0]+pairs[i][1]*(lo+hi)/2)
        out[ix] += hi-lo
        atoms.extend([(float(lo),ix),(float(hi),ix)])
    return np.array(out,float),atoms


def lp(atoms,c):
    matrix = [[1. for _ in atoms],[t for t,i in atoms]]
    goal = [c[i] for t,i in atoms]
    result = linprog(goal,A_eq=matrix,b_eq=[1.,.5],bounds=(0.,None),method="highs")
    assert result.success
    return result.fun


@pytest.mark.parametrize("seed",range(19))
def test_exact_and_linear_program(seed):
    rng = np.random.default_rng(seed)
    n,k = 6+seed%5,1+seed%8
    y = np.arange(n)%2
    f = rng.normal(size=(n,k))
    if seed%3==0:
        f[:,-1] = f[:,0]
    v = integrate(f,y)
    expected,cost = [],[]
    c = rng.normal(size=(3,k))
    for slope in v.slopes:
        w,atoms = exhaustive(v.losses,slope)
        expected.append(w)
        cost.append([lp(atoms,x) for x in c])
    np.testing.assert_allclose(v.weights,np.mean(expected,axis=0),atol=2.e-14)
    np.testing.assert_allclose(lower(v,c),np.mean(cost,axis=0),atol=1.e-9)
    assert v.regret<=v.bound+1.e-12
    assert -lower(v,-v.losses[None])[0]-v.losses.min()<=2*v.bound+1.e-12
    for u in (0.,.37,1.):
        x = np.logaddexp(0.,(1.-2*y)[:,None]*f)
        for i in range(n):
            ids = y==y[i]
            w = np.ones(n)
            t = u*min(ids.sum(),np.sqrt(3*n*ids.sum()/(ids.sum()+1.)))
            w[ids] -= t/ids.sum()
            w[i] += t
            np.testing.assert_allclose(w@x/n,v.losses+u*v.slopes[i],atol=1.e-14)
            assert w.min()>=0 and w[ids].sum()==pytest.approx(ids.sum())


def test_sharp_bound_and_rank_radius():
    # log loss columns (2,2,2,2) and (1,3,2.5,2.5).
    y = np.array([0,0,1,1])
    v = integrate(np.log(np.expm1(np.array([[2.]*4,[1.,3.,2.5,2.5]]).T))*(1-2*y[:,None]),y)
    np.testing.assert_allclose(v.weights,[.875,.125])
    assert v.regret==pytest.approx(v.bound)
    assert v.regret==pytest.approx(1/32)
    assert -lower(v,-v.losses[None])[0]-v.losses.min()==pytest.approx(2*v.bound)
    a = np.array([[10.,9.],[-5.,-4.],[1.,1.],[0.,6.]])
    assert stability(v,a,slack=0.)==pytest.approx(1/3)
    assert stability(v,a[:,:]*-1,slack=0.)==pytest.approx(1/3)
    a[3] = 0.
    assert np.isinf(stability(v,a))
    a[3] = 1.
    assert stability(v,a)==0.


@pytest.mark.parametrize("k",range(2,9))
def test_exact_duplicate_lines(k):
    y = np.array([0,1])
    v = integrate(np.zeros((2,k)),y)
    assert list(v.weights)==[1.]+[0.]*(k-1) and not v.switches
    assert v.bound==v.regret==0


@pytest.mark.parametrize("y,f,r",[
    ([1,1],[[1],[1]],1.),([0,1],[[1],[np.nan]],1.),
    ([0,1],[[1],[1]],-1.),([0,1],[[1],[1]],np.inf),
    ([0,1],[[1]],1.),([0,1],[1,1],1.),([0,1],[[],[]],1.)])
def test_bad_input(y,f,r):
    with pytest.raises(ValueError):
        integrate(f,y,r)


@pytest.mark.parametrize("n,pos",[(4,2),(50,1),(60,4),(150,100),(340,290)])
def test_dirichlet_match(n,pos):
    from boostpaths.corner_paths.vote import amplitude
    y = np.arange(n)<pos
    rays = np.zeros((n,n))
    target = np.zeros_like(rays)
    for c in (0,1):
        ids = np.where(y==c)[0]
        d = len(ids)
        h = amplitude(n,d)
        P = np.eye(d)-np.ones((d,d))/d
        rays[np.ix_(ids,ids)] = h*P
        alpha = max(1.,3.*n/(d*d)-1./d)
        target[np.ix_(ids,ids)] = (d/(d*alpha+1))*P
    np.testing.assert_allclose(rays.mean(axis=0),0.,atol=1.e-13)
    np.testing.assert_allclose(rays.T@rays/(3*n),target,atol=1.e-13)
    assert rays.min()>=-1.-1.e-14
