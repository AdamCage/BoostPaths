"""Independent finite differences and bounds for the conditional step."""
from itertools import product

import numpy as np
import pytest

from boostpaths.lattice_paths.integral import solve


@pytest.mark.parametrize("depth,mode",product((0,2,4,6),(0,1,2)))
def test_log_evidence_derivative_and_descent(depth,mode):
    rng = np.random.default_rng([231,mode,depth])
    n,lam,tau = 2**depth,2.1,.71
    g = rng.normal(0.,6.,n)
    h = rng.uniform(.2,8.,n)
    if depth>2:
        g[2:5] = h[2:5] = 0.
    def at(v):
        return solve(v,h,depth,mode,ridge=lam,power=tau)
    step,stats = at(g)
    intercept = tau*g.sum()/(lam+tau*h.sum())
    m = step-intercept
    np.testing.assert_allclose(m@h,0.,atol=2.e-11)
    assert g@m+1.e-10>=(h*m)@m
    assert tau*(g@m-.5*(h*m)@m)>=stats[3]-1.e-10
    assert g@step+1.e-10>=(h*step)@step
    # The array omits the constant's factor. Restrict differential probes
    # to the support of the fixed empirical curvature.
    eps = 2.e-5
    basis = np.eye(n)[h>0]
    grad,jac = [],[]
    for z in basis:
        a,ap = at(g+eps*z)
        b,bp = at(g-eps*z)
        grad.append((ap[3]-bp[3])/(2*eps))
        jac.append((a-b)[h>0]/(2*eps)-tau/(lam+tau*h.sum()))
    np.testing.assert_allclose(grad,tau*m[h>0],atol=4.e-8,rtol=3.e-8)
    np.testing.assert_allclose(jac,np.asarray(jac).T,atol=4.e-8,rtol=3.e-8)
    assert np.linalg.eigvalsh(jac).min()>-1.e-7


def test_pure_direction_against_all_additive_functions_and_a_zero_cell():
    rng = np.random.default_rng(42)
    for _ in range(50):
        h = rng.uniform(.1,10.,(2,2))
        g = rng.normal(size=(2,2))
        q = np.array([[1.,-1.],[-1.,1.]])/h
        np.testing.assert_allclose((q*h).sum(axis=0),0.,atol=1.e-14)
        np.testing.assert_allclose((q*h).sum(axis=1),0.,atol=1.e-14)
        # Compare with weighted least squares on the full additive design.
        a = np.array([[1.,0.,0.],[1.,0.,1.],[1.,1.,0.],[1.,1.,1.]])
        coef = np.linalg.solve(a.T@(h.ravel()[:,None]*a),a.T@g.ravel())
        residual = g.ravel()/h.ravel()-a@coef
        benefit = ((g*q).sum())**2/(h*q*q).sum()
        np.testing.assert_allclose(benefit,np.sum(h.ravel()*residual**2),atol=1.e-12)
        g[0,0] = h[0,0] = 0.
        assert solve(g.ravel(),h.ravel(),2,2)[1][4]==0.
