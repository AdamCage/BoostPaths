"""Independent constrained solves and training checks for the additive prefix."""
from itertools import product

import numpy as np
import pytest
from scipy.special import expit

from boostpaths.main_effects.smooth import block, fit_start
from boostpaths.scale_paths.trajectory import prepare


@pytest.mark.parametrize("k,rho",product([1,2,3,13,96,256],[0.,4.,380.]))
def test_two_rhs_matches_full_system(k,rho):
    rng = np.random.default_rng(k)
    n = rng.integers(1,100,size=k).astype(float)
    n[0] = 100000.
    old,grad = rng.normal(size=(2,k))
    old -= n@old/n.sum()
    diff = np.diff(np.eye(k),axis=0)
    a = np.diag(n*.25+4.)+rho*diff.T@diff
    b = .25*n*old+grad
    system = np.block([[a,n[:,None]],[n[None,:],np.zeros((1,1))]])
    ref = np.linalg.solve(system,np.r_[b,0.])[:-1]
    result = block(n,grad,old,rho)
    np.testing.assert_allclose(result,ref,atol=2.e-13,rtol=2.e-12)
    assert abs(n@result)<1.e-9


def reference(encoded,y,smooth):
    grid,_,sizes,_ = encoded
    bias = float(np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
    effects = [np.zeros(k) for k in sizes]
    design = [np.eye(k)[col] for col,k in zip(grid,sizes,strict=True)]
    q = []
    for k in sizes:
        d = np.diff(np.eye(k),axis=0)
        q.append(4*np.eye(k)+(4*(k-1) if smooth and k>2 else 0)*d.T@d)
    def predict():
        return bias+sum(x@b for x,b in zip(design,effects,strict=True))
    def loss():
        f = predict()
        return np.sum(np.logaddexp(0.,f)-y*f)+.5*sum(b@a@b for b,a in zip(effects,q,strict=True))
    curve = [loss()]
    for _ in range(6):
        for j,(x,a) in enumerate(zip(design,q,strict=True)):
            n = x.sum(0)
            m = x.T@x/4.
            b = m@effects[j] + x.T@(y-expit(predict()))
            full = np.block([[m+a,n[:,None]],[n[None,:],np.zeros((1,1))]])
            effects[j] = np.linalg.solve(full,np.r_[b,0.])[:-1]
        bias += 4.*np.mean(y-expit(predict()))
        curve.append(loss())
    return bias,effects,curve


@pytest.mark.parametrize("mode,constant",product(["ridge","smooth"],[True,False]))
def test_dense_design_agrees_after_each_pass(mode,constant):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(85,6))
    x[:,1] = 2.
    x[:,2] = x[:,0]>0
    x[:,3] = np.round(x[:,0])
    x[:,4] = x[:,5]
    y = (rng.random(len(x))<expit(x[:,0]-x[:,3]+x[:,4])).astype(int)
    if constant:
        y[:] = 1
    encoded = prepare(x,13)
    bias,effects,trace = fit_start(encoded,y,mode)
    ref,beta,curve = reference(encoded,y,mode=="smooth")
    np.testing.assert_allclose(bias,ref,atol=2.e-13)
    np.testing.assert_allclose(trace["loss"],curve,atol=2.e-12,rtol=2.e-14)
    for a,b in zip(beta,effects,strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-13,rtol=1.e-12)
    assert trace["drift"]<1.e-13


def test_binary_columns_get_no_order_penalty():
    rng = np.random.default_rng(8)
    x = (rng.normal(size=(200,11))>0).astype(float)
    y = (x[:,3]!=x[:,4]).astype(int)
    encoded = prepare(x,96)
    a,b,s = fit_start(encoded,y,"ridge")
    c,d,t = fit_start(encoded,y,"smooth")
    assert a==c and s==t
    np.testing.assert_array_equal(b,d)
