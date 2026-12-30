"""Direct ordered-tuple oracles independent of the multinomial compression."""
from itertools import product
from math import log

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import softmax

from boostpaths.paired_paths.weights import (collapse, entropy, grid, match, select,
                                             tuple_losses)
from boostpaths.stable_duo import entropy_weights


def fixture(p, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(2,size=65)
    a = rng.normal(size=(len(y),p))*1.85
    return a+(2*y[:,None]-1)*np.arange(p)/p, y


def direct(z,y,k,cap):
    p = z.shape[1]
    draws = np.array(list(product(range(p),repeat=k)))
    v = np.stack([z[:,row].mean(axis=1) for row in draws])
    cost = np.logaddexp(0.,v*(1.-2.*y)).mean(axis=1)
    if cost.mean() <= cap:
        q = np.ones(len(cost))/len(cost)
    else:
        t = brentq(lambda t: softmax(-t*cost)@cost-cap,0.,1.e5,xtol=1.e-13)
        q = softmax(-t*cost)
    w = np.bincount(draws.ravel(),weights=np.repeat(q,k)/k,minlength=p)
    return w, -q@np.log(q)/k, q@cost


@pytest.mark.parametrize("p,k",product([2,4,6],[1,2,4]))
@pytest.mark.parametrize("extra",[.001,2.])
def test_against_full_enumeration(p,k,extra):
    z,y = fixture(p,18)
    costs = tuple_losses(z,y,k)
    cap = min(tuple_losses(z,y,1))+extra
    expected,h,loss = direct(z,y,k,cap)
    w,q = collapse(costs,p,k,cap)
    np.testing.assert_allclose(w,expected,rtol=0.,atol=2.e-12)
    _,m = grid(p,k)
    assert q@costs == pytest.approx(loss,abs=2.e-13)
    assert (entropy(q)+q@np.log(m))/k == pytest.approx(h,abs=2.e-12)
    if k==1:
        np.testing.assert_allclose(w,entropy_weights(costs,extra),atol=1.e-12,rtol=0.)


@pytest.mark.parametrize("p",[1,2,6])
def test_additive_energy_cannot_change_marginals(p):
    z = np.linspace(.1,2.,p)
    for k in (1,2,4):
        freq,m = grid(p,k)
        w,q = collapse(freq@z,p,k,z.min()+.04)
        base = entropy_weights(z,.04)
        np.testing.assert_allclose(w,base,rtol=0.,atol=2.e-13)
        assert entropy(q)+q@np.log(m)==pytest.approx(k*entropy(base),abs=1.e-12)
        assert m.sum()==p**k and np.all(freq.sum(axis=1)==1.)
        assert not m.flags.writeable and not freq.flags.writeable


@pytest.mark.parametrize("p",[2,3,6])
def test_convex_loss_and_entropy_chain(p):
    for seed in range(7):
        z,y = fixture(p,seed)
        logits = tuple_losses(z,y,1)
        vals = [select(z,y,logits,.005,r) for r in ("single","pair","four")]
        assert np.all(np.diff([v[2]["rate"] for v in vals])>=-1.e-13)
        for w,prior,stats,*_ in vals:
            assert stats["rate"]<=entropy(w)+1.e-13
            assert stats["loss"]<=stats["expected"]+1.e-13<=min(logits)+.005+2.e-13
            assert stats["expected"]<=stats["linear"]+1.e-13
            assert entropy(w)>=entropy(prior)-1.e-13
        matched = select(z,y,logits,.005,"matched")[0]
        assert entropy(matched)==pytest.approx(entropy(vals[-1][0]),abs=1.e-12)
        assert matched@logits<=vals[-1][0]@logits+1.e-12


def test_exchangeable_complementary_paths_and_repetition():
    # Path 2 has larger loss than path 1, but protects the first case.
    z = np.array([[0.,0.,4.],[4.,4.,-.55]])
    y = np.ones(2)
    a = tuple_losses(z,y,1)
    assert a[2]>a[0]
    single = select(z,y,a,.001,"single")[0]
    w,_,stats,*_ = select(z,y,a,.001,"four")
    assert w[2]>single[2]+.2
    assert w[0]==pytest.approx(w[1])
    assert stats["linear"]>min(a)+.001>stats["loss"]
    assert stats["entropy"]==pytest.approx(log(3))
    np.testing.assert_allclose(match(a,log(2)),[.5,.5,0.])


@pytest.mark.parametrize("rule",["pair","four","tight","matched","stack","uniform"])
def test_chunking_and_permutation_equivariance(rule):
    z,y = fixture(6,72)
    z = np.tile(z,(40,1))
    y = np.tile(y,40)
    order = np.array([3,5,4,0,1,2])
    single = tuple_losses(z,y,1)
    w = select(z,y,single,.004,rule)[0]
    u = select(-z[::-1,order],1-y[::-1],single[order],.004,rule)[0]
    np.testing.assert_allclose(w[order],u,rtol=0.,atol=5.e-11)


def test_constant_extreme_and_infeasible_inputs():
    z,y = fixture(3,72)
    costs = tuple_losses(np.full((3,3),-1100.),np.zeros(3),4)
    assert not costs.any()
    w,q = collapse(costs,3,4,0.)
    np.testing.assert_allclose(w,[1/3]*3)
    np.testing.assert_allclose(q,grid(3,4)[1]/81.)
    with pytest.raises(ValueError):
        collapse([.2,.3],2,1,.1)
    with pytest.raises(ValueError):
        tuple_losses(z,y,8)
    with pytest.raises(ValueError):
        tuple_losses(z,y+1,2)
    with pytest.raises(ValueError):
        tuple_losses(z*np.nan,y,4)
    with pytest.raises(ValueError):
        select(z,y,tuple_losses(z,y,1),.01,"unknown")
