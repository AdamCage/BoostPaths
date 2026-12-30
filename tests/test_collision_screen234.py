"""Direct enumerations for bit search, held-back decisions and unchanged controls."""
from itertools import combinations
from math import comb
import pickle

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.collision_paths import CollisionPathBoost
from boostpaths.collision_paths import screen
from boostpaths.contrast_paths import SubspacePathBoost
from boostpaths.fast_routes import CompiledAligned


def packed(a):
    return np.ascontiguousarray(np.packbits(a,axis=-1)).view(np.uint64)


@pytest.mark.parametrize("seed", [9, 735, 31, 455])
def test_search_against_all_subsets(seed):
    rng = np.random.default_rng(seed)
    d, length = 10, screen.LENGTH
    bits = rng.integers(2, size=(72,d,length), dtype=np.int64)
    labels = rng.integers(2, size=(len(bits),length), dtype=np.int64)
    # Force many collisions, including repeated hits and complements.
    bits[:3] = 0
    labels[:3] = 1
    bits[3:7,-1] = 1-bits[3:7,0]
    x = rng.integers(2,size=(d+1,screen.PILOT),dtype=np.int64)
    x[-1] = 0
    y = 1-x[1]^x[4]^x[6]^x[9]
    keys = screen._codes(bits)
    assert np.array_equal(keys,screen._codes(1-bits))
    target = screen._codes(labels[:,None,:])[:,0]
    terms,values,counts = screen._join(keys,target,packed(x),packed(y))
    assert not counts[3:].any()
    for k in (2,3,4):
        direct = {}
        total = 0
        for js in combinations(range(d),k):
            polarity = labels ^ np.bitwise_xor.reduce(bits[:,js],axis=1)
            hits = 1 if k==2 else (polarity==polarity[:,:1]).all(axis=1).sum()
            total += hits
            if hits:
                errors = (y ^ np.bitwise_xor.reduce(x[list(js)],axis=0)).sum()
                direct[js] = abs(len(y)-2*errors)
        i = k-2
        assert counts[i]==total
        assert len(set(map(tuple,terms[i])))==screen.KEEP
        assert values[i].tolist()==sorted(direct.values(),reverse=True)[:screen.KEEP]
        for ix,score in zip(terms[i],values[i],strict=True):
            assert direct[tuple(ix[:k])]==score
            assert np.all(ix[k:]==d)


def test_no_hit_except_pairs():
    x = np.zeros((8,12),np.uint64)
    terms,scores,counts = screen._join(np.zeros((2,7),np.int64),np.ones(2,np.int64),x,x[-1])
    assert counts.tolist()==[21,0,0,0,0]
    assert (terms[1:]==-1).all() and (scores[1:]==-1).all()


def test_limits_on_equal_signatures_count_interrupted_lists():
    d = 48
    x = np.zeros((d+1,12),np.uint64)
    keys = np.zeros((1,d),np.int64)
    _,_,counts = screen._join(keys,keys[:,0],x,x[-1])
    for k in (3,4):
        unlimited = [comb(d-1-j,k-2) for _,j in combinations(range(d),2)]
        assert counts[k-2]==sum(min(a,screen.LIMIT) for a in unlimited)
        assert counts[k]==sum(a>screen.LIMIT for a in unlimited)


@pytest.mark.parametrize("positive",[1,2,4,6,8])
def test_check_tail_by_all_label_assignments(positive):
    n = 9
    choices = list(combinations(range(n),positive))
    b = np.arange(n)%2==0
    all_hits = np.asarray([b[list(js)].sum() for js in choices])
    for i,js in enumerate(choices):
        y = np.isin(np.arange(n),js)
        for t in (1,-1):
            prob = np.mean(t*all_hits>=t*all_hits[i])
            assert screen.verify(b,y,t)==pytest.approx(prob)
        assert screen.verify(b,y,0)==1.
    assert screen.verify(b,np.ones(n),1)==1.
    assert screen.verify(~np.ones(n,bool),np.arange(n)%2,-1)==1.


@pytest.mark.parametrize("d,k",[(24,2),(55,3),(128,4),(197,4)])
def test_oriented_recovery_without_marginal_filter(d,k):
    n = 1500
    rng = np.random.default_rng(945)
    # Guaranteed to be within the random subset even beyond the cap.
    cols = np.random.default_rng([13,234]).permutation(d)[5:5+k]
    grid = rng.integers(2,size=(d,n),dtype=np.uint8)
    y = np.bitwise_xor.reduce(grid[cols],axis=0)
    for target in (y,1-y):
        fields,cuts,r = screen.discover(grid,np.full(d,2),target,13)
        assert r["width"]==min(d,screen.WIDTH)
        assert sorted(fields)==sorted(cols) and (cuts==0).all()
        assert r["passed"] and r["direction"]==(1 if target is y else -1)
        assert r["tail"]<1.e-50


def test_confirmation_labels_cannot_change_proposal():
    n,d,seed = 900,13,16
    x = np.random.default_rng(19).integers(2,size=(d,n),dtype=np.uint8)
    y = x[4]^x[2]^x[3]
    rng = np.random.default_rng([seed,234])
    rng.permutation(d)
    held = rng.permutation(n)[2*n//3:]
    f,levels,q = screen.discover(x,np.full(d,2),y,seed)
    assert len(f)==len(levels)==3 and q["passed"]
    y[held] ^= 1
    f,levels,r = screen.discover(x,np.full(d,2),y,seed)
    assert not r["passed"] and len(f)==len(levels)==0
    for key in ("fields","cuts","scores","truncated","gain","direction"):
        assert r[key]==q[key]


@pytest.mark.parametrize("d,n",[(50,255),(1,500),(4,300)])
def test_missing_support(d,n):
    x = np.zeros((d,n),np.uint8)
    f,c,r = screen.discover(x,np.full(d,2),np.zeros(n),21)
    assert not r["passed"] and len(f)==len(c)==0 and r["tail"]==1.


def test_control_matching_and_compiled_predictor():
    rng = np.random.default_rng(1001)
    x = rng.normal(size=(810,35))
    y = np.where(x[:,[2,4,8,12]].prod(axis=1)>0, "odd", "even")
    z = rng.normal(size=(21,x.shape[1]))
    a = CollisionPathBoost(n_estimators=7,random_state=945)
    b = clone(a).set_params(mode="pure")
    ref = SubspacePathBoost(n_estimators=7,random_state=945).fit(x,y)
    np.testing.assert_array_equal(b.fit(x,y).predict_proba(z),ref.predict_proba(z))
    a.fit(x,y)
    r = a.collision_["full"]
    assert r["selected"]>0 and r["after"]>0
    pred = a.decision_function(z)
    fast = CompiledAligned().capture(a)
    for model in (pickle.loads(pickle.dumps(a)),fast):
        np.testing.assert_array_equal(model.decision_function(z),pred)
        bias,phi = model.explain(z,reference=x[5])
        np.testing.assert_allclose(bias+phi.sum(1),pred,rtol=0.,atol=1.e-10)
    with pytest.raises(ValueError,match="Invalid collision"):
        b.set_params(mode="no").fit(x,y)

@pytest.mark.parametrize("degree", [3,4])
def test_one_exact_complement_with_no_false_matches(degree):
    # Seven independent basis codes give distinct keys for every subset.
    d = 7
    bits = np.zeros((1,d,screen.LENGTH),np.int64)
    bits[0,np.arange(d),np.arange(1,d+1)] = 1
    wanted = [0,2,4,6][:degree]
    target = 1-np.bitwise_xor.reduce(bits[:,wanted],axis=1)
    x = np.zeros((d+1,12),np.uint64)
    terms,scores,counts = screen._join(screen._codes(bits),screen._codes(target[:,None,:])[:,0],x,x[-1])
    assert counts.tolist()==[21,int(degree==3),int(degree==4),0,0]
    assert terms[degree-2,0,:degree].tolist()==wanted
    assert scores[degree-2,0]==screen.PILOT and scores[degree-2,1]==-1
