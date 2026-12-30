"""Independent LPs for the search over all signed challengers and weight witnesses."""
from fractions import Fraction as F
from itertools import product
from random import Random

import numpy as np
import pytest
from scipy.optimize import linprog

from boostpaths.horizon_paths import ReferencePanel, margin_radius
from boostpaths.horizon_paths.dual import _inversion


def _oracle(h,b,m):
    r = linprog([0]*m+[1]*(len(b)-m),A_ub=[h],b_ub=[0],
                A_eq=[np.ones(len(b)),b],b_eq=[1,sum(b[:m])/m],
                bounds=(0,1/m),method="highs")
    assert r.status in (0,2)
    return r.fun if r.success else np.inf


def _all(phi,k,b,m,slack):
    center = phi[:m].mean(axis=0)
    order = np.argsort(-abs(center),kind="stable")
    for i,j,s in product(order[:k],order[k:],(-1,1)):
        h = np.sign(center[i])*phi[:,i]-s*phi[:,j]-slack
        yield _oracle(h,b,m)


def _dual_check(h,b,m,seed):
    cert = margin_radius(h,b,m,seed=seed)
    assert cert.probes<=len(h)*(len(h)-1)//2+1
    base = F(sum(b[:m]),m)
    z = [a+cert.multiplier*(v-base) for a,v in zip(h,b,strict=True)]
    left = sum(z[:m])
    spent = F(0)
    # Independent lower certificate. Even if calibration is dropped, does
    # adding the multiplier force the recorded amount of mass to be spent?
    for x,y in zip(sorted(z[:m],reverse=True),sorted(z[m:])):
        if left<=0 or x<=y:
            break
        take = min(F(1),left/(x-y))
        spent += take
        left -= take*(x-y)
    if cert.radius is None:
        assert left>0 and cert.weights is None
        return
    q = cert.weights
    assert left<=0 and spent/m==cert.radius
    assert sum(q)==1 and min(q)>=0 and max(q)<=F(1,m) and sum(q[m:])==cert.radius
    assert sum(u*v for u,v in zip(q,b,strict=True))==base
    assert sum(u*v for u,v in zip(q,h,strict=True))<=0


@pytest.mark.parametrize("m",[1,2])
def test_all_ternary_inputs_and_ties(m):
    for seed,values in enumerate(product((-1,0,1),repeat=6)):
        _dual_check(values[:3],values[3:],m,seed)


@pytest.mark.parametrize("n,m",[(4,1),(4,2),(4,3),(8,4),(24,17),(90,13)])
def test_random_exact_certificates(n,m):
    rng = Random(n+m)
    for seed in range(28):
        h = [rng.randrange(-5,9) for _ in range(n)]
        b = [rng.randrange(-3,4) for _ in range(n)]
        _dual_check(h,b,m,seed)


def test_inversion_sampler_and_parallel_lines():
    rng = Random(10)
    ids = list(range(10))
    assert _inversion(ids,ids,rng) is None
    target = [4,1,3,7,9,2,6,5,0,8]
    inv = {(i,j) for i in ids for j in ids if i<j and target.index(i)>target.index(j)}
    assert {_inversion(ids,target,rng) for _ in range(1000)}==inv
    assert margin_radius([1]*10,list(range(10)),5).radius is None
    assert margin_radius([1,-1],[0,1],1).radius is None
    assert margin_radius([1,-1],[0,0],1).radius==F(1,2)


def test_sparse_witness_is_sharp():
    b = np.array([0,0,-1,2])
    h = np.array([1,1,-3,-3])
    phi = np.column_stack(((10-b+h)/2,(10-b-h)/2))
    ans = ReferencePanel(b,2).boundary(phi,k=1)
    assert ans.distance==pytest.approx(.25)
    assert sum((ans.weights>0)&(ans.weights<.5))==3
    np.testing.assert_allclose(ans.weights[2:],[1/6,1/12])
    assert margin_radius(h,b,2).radius==F(1,4)
    np.testing.assert_allclose(ans.weights@phi,[5.,5.])


@pytest.mark.parametrize("n,m,k",[(3,1,1),(4,2,3),(5,4,1),(8,4,3),(8,2,2)])
@pytest.mark.parametrize("fixed",[False,True])
def test_geometric_solver_against_every_lp(n,m,k,fixed):
    rng = np.random.default_rng(42+31*n+k)
    for j in range(5):
        b = rng.normal(size=n)
        x = rng.normal(size=(n,5))
        if j%2:
            b = b.round()
            x = x.round(1)
        if j==4:
            b.fill(3.)
        panel = ReferencePanel(b,m,fixed=fixed)
        eps = 1.e-5
        a = panel.boundary(x,k=k,slack=eps)
        expected = min(_all(x,k,b if fixed else np.zeros(n),m,eps))
        assert a.distance==pytest.approx(expected,abs=1.e-8)
        if not np.isfinite(a.distance):
            assert a.weights is None
            continue
        q = a.weights
        assert np.isclose(q.sum(),1.) and min(q)>=0. and max(q)<=1./m+1.e-12
        assert np.isclose(q[m:].sum(),a.distance)
        if fixed:
            assert np.isclose(q@b,b[:m].mean())
        assert np.sum((q>1.e-11)&(q<1./m-1.e-11))<=2+int(fixed)
        g = q@x
        assert np.sign(x[:m,a.selected].mean())*g[a.selected]<=abs(g[a.outside])+eps+1.e-9


def test_ties_constant_baseline_and_unreachable():
    p = ReferencePanel([2,2,2],1)
    x = np.array([[1.,-1.],[2.,1.],[3.,1.]])
    assert p.boundary(x,k=1).distance==0.
    assert p.boundary(x+np.array([3.,0.]),k=1).distance==np.inf
    q = ReferencePanel([0,1,2],1)
    assert len(q.vertices)==1
    assert q.boundary([[2,1],[0,1],[0,1]],k=1).distance==np.inf


@pytest.mark.parametrize("n,m",[(4,0),(1,1),(4,4),(8,True),(2,1.2)])
def test_bad_panel(n,m):
    with pytest.raises(ValueError):
        ReferencePanel(np.ones(n),m)
    with pytest.raises(ValueError):
        margin_radius([1]*n,[2]*n,m)


def test_bad_values_and_panel_budget():
    with pytest.raises(ValueError):
        ReferencePanel([1.,np.nan,2.],1)
    with pytest.raises(ValueError):
        ReferencePanel(np.arange(20),10)
    a = ReferencePanel(np.arange(3),2)
    for x,k,eps in ((np.ones((2,2)),1,0.),(np.zeros((3,2)),2,0.),
                    (np.zeros((3,2)),1,-1.),(np.full((3,2),np.nan),1,0.)):
        with pytest.raises(ValueError):
            a.boundary(x,k=k,slack=eps)
