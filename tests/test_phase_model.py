"""Invariants of the 65-round three-task research estimator."""
import numpy as np
import pytest
from scipy.special import softmax
from sklearn.tree import DecisionTreeRegressor

from boostpaths.phase_model import fit_path, schedule, STEPS


@pytest.fixture
def sample():
    rng = np.random.default_rng(5911523)
    return rng.normal(size=(64, 5)), rng.normal(size=(15,5)), rng.integers(0,8,size=64)


@pytest.mark.parametrize("k", [1,2,3,8])
def test_common_start_and_query_independence(sample,k):
    x,xt,labels = sample
    y = labels % k if k>1 else labels
    args = (x,y,xt,k)
    plain = fit_path(*args,"plain",14)
    late = fit_path(*args,"late",14)
    np.testing.assert_array_equal(late[:34],plain[:34])
    np.testing.assert_array_equal(late[:,:len(x)],fit_path(x,y,xt[:0],k,"late",14))
    if k>1:
        np.testing.assert_allclose(late.sum(-1),0,atol=2e-13)
    else:
        np.testing.assert_array_equal(late[0],y.mean())
    assert late.shape == (66,len(x)+len(xt),k)


@pytest.mark.parametrize("k", [1,2,3,8])
def test_target_in_leaf_and_boundary_reset(sample,k):
    x,xt,labels = sample
    y = labels%k if k>1 else labels
    fits = {}
    for mode in ("late","reset","shrink"):
        trees = {}
        z = fit_path(x,y,xt,k,mode,12,observer=lambda t,tree: trees.update({t:tree}))
        fits[mode] = z
        assert len(trees)==STEPS
        for t in (1,2,33,34,35,65):
            prev = z[t-1,:len(x)]
            grad = np.eye(k)[y]-softmax(prev,axis=1) if k>1 else y[:,None]-prev
            g = .08*k*grad
            if t>33:
                if mode=="shrink":
                    g = g/3
                elif mode=="reset" and t==34:
                    g = g/5
                else:
                    g = (g+2*(prev-z[t-2,:len(x)]))/5
            leaf = trees[t].apply(x)
            for a in np.unique(leaf):
                inc = (z[t,:len(x)]-prev)[leaf==a]
                np.testing.assert_allclose(inc,np.tile(g[leaf==a].mean(0),(len(inc),1)),atol=1e-13)
    for p in fits.values():
        np.testing.assert_array_equal(p[:34],fits["late"][:34])
    assert np.max(abs(fits["late"][34]-fits["reset"][34]))>0


def test_reproduces_earlier_three_class_pilot():
    # Independent reference, including the exact formula before projecting on a tree.
    rng = np.random.default_rng(591436)
    x = rng.normal(size=(512,8))
    a,b = x[:,0],x[:,1]
    truth = softmax(np.stack((a,b,-a-b),axis=1),axis=1)
    y = (rng.random((512,1))>truth.cumsum(1)).sum(1)[:128]
    z = np.zeros((len(x),3))
    v = np.zeros_like(z)
    path = fit_path(x[:128],y,x[128:],3,"late",67310)
    for t in range(1,66):
        w = .08*3*(np.eye(3)[y]-softmax(z[:128],axis=1))
        update = (w+2*v[:128])/5 if t>33 else w
        tree = DecisionTreeRegressor(max_depth=2,min_samples_leaf=6,random_state=67310+t)
        v = tree.fit(x[:128],update).predict(x)
        z += v
        np.testing.assert_allclose(z,path[t],atol=1e-12,rtol=0.)


def test_missing_class_and_no_response(sample):
    x,xt,_ = sample
    z = fit_path(x,np.zeros(len(x)),xt,8,"plain",1)
    assert np.isfinite(z).all() and (softmax(z,axis=-1)>0).all()
    np.testing.assert_array_equal(fit_path(x,np.full(len(x),7),xt,1,"push",1),7.)
    with pytest.raises(ValueError):
        fit_path(x,np.full(len(x),2),xt,2,"late",1)
    with pytest.raises(ValueError):
        schedule("unknown",1)


@pytest.mark.parametrize("switch",[17,33,49])
def test_rate_and_memory_controls(switch):
    assert schedule("push",1,switch)==(1.,0.)
    assert schedule("push",switch,switch)==(1.25,-.25)
    assert schedule("fast",switch,switch)==(1.25,0.)
    assert schedule("reset",switch+1,switch)==(.2,0.)
    u,v = schedule("late",switch+1,switch)
    assert abs(u/(1-v)-schedule("shrink",switch+1,switch)[0])<1e-15
    assert u == schedule("damp",switch+1,switch)[0]
