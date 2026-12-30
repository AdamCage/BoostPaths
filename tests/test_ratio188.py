"""Independently enumerate pruning laws and all binary labels on the score rows."""
from itertools import product

import numpy as np
import pytest
from scipy.special import expit, logsumexp

from boostpaths.ratio_kernel import candidate, ratio


def dense(ids, f, y, a, b, prior, ridge, power, scale):
    # Complete 2x2 tree. The score contributions are computed from the actual
    # predictions of every pruning, without using the message-passing code.
    p = expit(f)
    h = p*(1-p)
    g = y-p

    def deltas(rows, strength):
        steps = np.zeros((3,4))
        for j, lab in enumerate(([0,0,1,1],[0,1,-1,-1],[-1,-1,0,1])):
            left,right = [np.flatnonzero(np.asarray(lab)==k) for k in (0,1)]
            mass = np.array([h[rows][np.isin(ids[rows],part)].sum() for part in (left,right)])
            grad = np.array([g[rows][np.isin(ids[rows],part)].sum() for part in (left,right)])
            z = np.array([-mass[1],mass[0]])
            v = z*(strength*grad@z)/(ridge*(z@z)+strength*(mass@z**2))
            steps[j,left] = v[0]
            steps[j,right] = v[1]
        return steps

    offsets = deltas(a,1.)
    full = deltas(np.arange(len(ids)),power)
    patterns = np.array([[0,0,0],*[[1,i,j] for i,j in product(range(2),repeat=2)]])
    mass = np.array([1.-prior,*[prior**(1+i+j)*(1-prior)**(2-i-j) for i,j in product(range(2),repeat=2)]])
    proposal = (patterns@offsets)[:,ids[b]]*scale
    loss = np.logaddexp(0.,f[b]+proposal)-y[b]*(f[b]+proposal)
    log_ratio = loss[0].sum()-loss.sum(1)
    logz = logsumexp(np.log(mass)+log_ratio)
    q = np.exp(np.log(mass)+log_ratio-logz)@patterns
    step = g.sum()*power/(ridge+power*h.sum())+q@full
    return q,logz,step


@pytest.mark.parametrize("scale", [.1,1.,1.5])
@pytest.mark.parametrize("prior", [.2,.5,.9])
def test_pruning_identity(scale,prior):
    rng = np.random.default_rng(188)
    ids = np.tile(np.arange(4),4)
    a,b = np.arange(12),np.arange(12,16)
    f = rng.normal(size=len(ids))
    p = expit(f)
    y = (rng.random(len(ids))<p).astype(int)
    mean = 0.
    for labels in product([0,1],repeat=4):
        y[b] = labels
        step,retain,active,z = ratio(ids,np.array([2,2]),f,y,y-p,p*(1.-p),
                                     a,b,np.arange(len(y)),1.2,.7,prior,scale)
        q,expected,raw = dense(ids,f,y,a,b,prior,1.2,.7,scale)
        assert np.all(active)
        np.testing.assert_allclose(z,expected,atol=2e-13)
        np.testing.assert_allclose(retain,q,atol=2e-13)
        np.testing.assert_allclose(step,raw,atol=2e-13)
        mean += np.exp(z)*np.prod(np.where(y[b],p[b],1.-p[b]))
    assert mean == pytest.approx(1.,abs=1e-13,rel=0.)


def test_one_child_and_no_split():
    ids = np.array([0,0,1,1,2,3])
    f = np.zeros(len(ids))
    y = np.array([0,0,1,1,1,0])
    a,b = np.arange(4),np.arange(4,6)
    for fan in (np.array([],int),np.array([2,2])):
        row_ids = ids if len(fan) else np.zeros_like(ids)
        step,q,active,z = ratio(row_ids,fan,f,y,y-.5,np.full(len(y),.25),a,b,
                                np.arange(len(y)),2.,.5,.5,1.)
        assert z == pytest.approx(0.,abs=1e-14)
        if len(fan):
            np.testing.assert_array_equal(active,[False,True,False])
            np.testing.assert_array_equal(q,[1.,.5,1.])
            np.testing.assert_array_equal(step[2:],0.)
        else:
            assert step.shape == (1,) and not q.size


def test_discovery_ignores_labels_on_score_rows():
    ids = np.tile(np.arange(4),4)
    rng = np.random.default_rng(9)
    g,h = rng.normal(size=16),rng.uniform(.01,.25,16)
    args = (ids,np.array([2,2]),g,h,np.arange(8),2.,1.)
    before = candidate(*args)
    g[8:] += 1.e6
    h[8:] *= 100.
    after = candidate(*args)
    for x,y in zip(before,after,strict=True):
        np.testing.assert_array_equal(x,y)
