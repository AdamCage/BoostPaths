"""Bounds and complementary-background API. No external data or random benchmarks."""
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from boostpaths.cube_paths import CubePathBoost
from boostpaths.fast_routes import CompiledAligned
from research.cube240.binary import explain_uniform_binary
from research.cube240.moments import verify, weight


def test_exact_examples():
    assert verify()[:2] == (4,Fraction(76,25))
    for m in range(1,81):
        one = weight(m,1)-Fraction(1,m)
        paired = one-Fraction(1,m)
        assert 0 < one <= Fraction(3,2) and (one==Fraction(3,2))==(m==2)
        assert 0 <= paired <= 1 and (paired==1)==(m in (2,3))


@pytest.mark.parametrize("pairs", [True, 0, -4, 1.5, None])
def test_invalid_pairs(pairs):
    with pytest.raises(ValueError,match="positive integer"):
        explain_uniform_binary(None, [[1]], pairs=pairs)


@pytest.mark.parametrize("x", [[], [[]], [[2,0]], [[.01,1]], [[np.nan,1]], [1], [["1"]]])
def test_invalid_domains(x):
    with pytest.raises(ValueError,match="binary matrix"):
        explain_uniform_binary(None, x)


class Linear:
    def __init__(self):
        self.seen = []

    def explain(self,x,*,reference,groups):
        self.seen.append(reference.copy())
        np.testing.assert_array_equal(groups,np.arange(x.shape[1]))
        return reference @ np.array([3,-1]), (x-reference)*[3,-1]


def test_one_pair_is_exact_for_an_additive_function():
    x = np.array(list(product([0,1],repeat=2)))
    for seed in range(4):
        model = Linear()
        b,phi = explain_uniform_binary(model,x,pairs=1,random_state=seed)
        assert b == 1.
        np.testing.assert_array_equal(phi, (x-.5)*[3,-1])
        np.testing.assert_array_equal(model.seen[0]+model.seen[1],np.ones(2))


def test_cube_snapshot_support_and_pointwise_mse():
    x = np.array(list(product([0.,1.],repeat=4)))
    y = (x[:,0]!=x[:,1]) ^ ((x[:,2]+x[:,3])==2.)
    train = np.tile(x,(18,1))
    model = CubePathBoost(n_estimators=5,random_state=77).fit(train,np.tile(y,18))
    fast = CompiledAligned().capture(model)
    truth = model.decision_function(x)
    vals = np.array([fast.explain(x,reference=z)[1] for z in x])
    pop = vals.mean(axis=0)
    paired = .5*(vals+vals[::-1])
    independent = .5*(vals[:,None]+vals[None,:])
    assert np.abs(pop).max() > .001
    np.testing.assert_allclose(vals*vals[::-1],0.,atol=1.e-13,rtol=0.)
    np.testing.assert_allclose(((independent-pop)**2).mean(axis=(0,1))-
                               ((paired-pop)**2).mean(axis=0),pop**2/2,
                               atol=1.e-13,rtol=0.)
    for estimator in model, fast:
        base, phi = explain_uniform_binary(estimator,x,pairs=3,random_state=822)
        np.testing.assert_allclose(base+phi.sum(axis=1),truth,atol=1.e-12,rtol=0.)
        inds = np.random.default_rng(822).integers(2,size=(3,4)) @ [8,4,2,1]
        np.testing.assert_allclose(phi,paired[inds].mean(axis=0),atol=1.e-12,rtol=0.)
