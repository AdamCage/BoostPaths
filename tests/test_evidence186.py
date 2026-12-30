"""Independent checks for the two terms in a gate and the fixed-tree utility identity."""
from itertools import product
from math import log

import numpy as np
import pytest

from boostpaths.subtree_kernel import contrast, integrate


@pytest.mark.parametrize("factor", (1., 2.))
@pytest.mark.parametrize("n", (2, 4, 8))
def test_isolating_gain(factor, n):
    rng = np.random.default_rng(186+n)
    for _ in range(50):
        h = rng.lognormal(size=n)
        g = rng.normal(size=n)
        ridge = factor * rng.uniform(.25, 4.)
        mean, full, _ = contrast(g, h, ridge, 1.)
        half_mean, half, _ = contrast(g, h, ridge/2, .5)
        np.testing.assert_allclose(mean, half_mean, atol=1e-14)
        np.testing.assert_allclose(full-half, .25*(g @ mean), atol=1e-14)
        assert abs(h @ mean)<1e-12


@pytest.mark.parametrize("beta", (.01, .5, 1.))
@pytest.mark.parametrize("pi", (.03, .5, .99))
def test_fixed_tree_bound_with_all_penalties(beta, pi):
    rng = np.random.default_rng(166)
    for _ in range(10):
        g = rng.normal(size=4)
        h = rng.lognormal(size=4)
        ridge = rng.uniform(.1, 3.)
        basis = [np.array([h[2:].sum()]*2+[-h[:2].sum()]*2),
                 np.array([h[1],-h[0],0.,0.]),np.array([0.,0.,h[3],-h[2]])]
        for j,k in enumerate(basis):
            basis[j] /= np.linalg.norm(k[[0,2]] if j==0 else k)

        def utility(v):
            return g @ v-.5*h @ (v*v)

        predictions, utility_terms, log_prior, costs = [], [], [], []
        for flags in [(0,0,0), *((1,a,b) for a,b in product([0,1],repeat=2))]:
            x = np.stack(basis,axis=1)[:,np.asarray(flags,bool)]
            precision = ridge*np.eye(x.shape[1])+beta*x.T @ (h[:,None]*x)
            mu = np.linalg.solve(precision, beta*x.T @ g)
            v = x @ mu
            c = .5*(ridge*(mu @ mu)+np.linalg.slogdet(precision/ridge)[1])
            k = sum(flags)
            prior = k*log(pi)+((3 if flags[0] else 1)-k)*log(1-pi)
            predictions.append(v)
            utility_terms.append(beta*utility(v)-c+prior)
            log_prior.append(prior)
            costs.append(c)
        u, _, _, logz = integrate(np.arange(4),np.array([2,2]),g,h,ridge,beta,pi,True)
        v = u-beta*g.sum()/(ridge+beta*h.sum())
        q = np.exp(utility_terms-np.float64(logz))
        kl = q @ (np.log(q)-log_prior)
        variance = q @ ((predictions-v)**2 @ h)
        value = beta*utility(v)-kl-q@costs-.5*beta*variance
        np.testing.assert_allclose(q.sum(),1.,atol=2e-13)
        np.testing.assert_allclose(value,logz,atol=2e-13)
        assert value+1.e-12 >= max(utility_terms)
