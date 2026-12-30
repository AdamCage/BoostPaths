"""Direct score oracle, path identity, and original-field Shapley checks."""
import itertools
from math import comb
from sklearn.base import clone
import numpy as np
import pytest

from boostpaths.shared_paths import SharedBoost
from boostpaths.pooled_paths import PooledBoost
from boostpaths.canopy_paths.model import _encode


@pytest.mark.parametrize("seed",range(9))
def test_exact_replacement_of_previous_shared(seed):
    rng = np.random.default_rng(seed)
    n = 575
    x = rng.normal(size=(n,9))
    x[:,1] = 0.
    x[:,4] = np.round(x[:,4],0)
    y = (rng.random(n)+x[:,0]*x[:,2]>.5).astype(int)
    cfg = dict(max_bins=37+seed,n_estimators=22,patience=6,min_leaf=3,max_depth=6,
               l2=2.+seed,logit_l2=.05*seed)
    train = (x[:450],y[:450])
    valid = (x[450:],y[450:])
    a = SharedBoost(**cfg).fit(*train,eval_set=valid)
    b = PooledBoost(mode="shared",**cfg).fit(*train,eval_set=valid)
    for k in ("rules_","values_","validation_curve_"):
        np.testing.assert_array_equal(getattr(a,k),getattr(b,k))
    np.testing.assert_array_equal(a.decision_function(x),b.decision_function(x))
    assert clone(a).get_params()==a.get_params()


def quality(sel,side,g,h,reg,minimum):
    a,b = sel[~side[sel]],sel[side[sel]]
    if min(len(a),len(b))<minimum:
        return 0.
    share = h[b].sum()/h[sel].sum()
    column = side[sel]-share
    return (g[sel]@column)**2/((h[sel]@np.square(column))+reg)


@pytest.mark.parametrize("mode",["shared","selective","common","scout"])
@pytest.mark.parametrize("seed",range(5))
def test_whole_level_against_direct_predicates(seed,mode):
    rng = np.random.default_rng(42+seed)
    x = rng.normal(size=(512,4))
    x[:,1] = np.round(x[:,1])
    y = (((x[:,1]>0.)^(x[:,2]>0.))&(x[:,0]>-.4))|(x[:,3]>.9)
    y ^= rng.random(len(x))<.12
    y = y.astype(int)
    clf = SharedBoost(mode=mode,n_estimators=3,max_depth=4,max_bins=6,min_leaf=5,
                      l2=2.,interaction=.08,adoption=.25).fit(x,y)
    bins = _encode(x,clf.thresholds_)
    logits = np.full(len(x),clf.intercept_)
    tests = {(j,c):bins[:,j]>c for j,th in enumerate(clf.thresholds_) for c in range(len(th))}
    for levels,rules,values in zip(clf.levels_,clf.rules_,clf.values_):
        p = 1./(1.+np.exp(-logits))
        g = y-p-clf.stabilizer_*(logits-clf.intercept_)
        h = p*(1.-p)+clf.stabilizer_
        assert values[0]==pytest.approx(clf.learning_rate*g.sum()/(h.sum()+clf.l2))
        regions = {0:np.arange(len(x))}
        for level,row in enumerate(levels):
            assert row[0]==len(regions)
            if not regions:
                break
            def scores(a):
                return np.array([quality(r,a,g,h,clf.l2,clf.min_leaf) for r in regions.values()])
            ranks = {k:scores(v) for k,v in tests.items()}
            best = max(v.sum() for v in ranks.values())
            assert row[6]==pytest.approx(best)
            offer = best
            if mode!="shared":
                # When a free XOR replaces the first bit, the original anchor
                # is no longer stored. In this continuous fixture it is unique.
                aid = max(ranks,key=lambda k:ranks[k].sum()) if row[11] else (int(row[1]),int(row[2]))
                a = tests[aid]
                base = ranks[aid]
                for (j,_),b in tests.items():
                    if j==aid[0]:
                        continue
                    for pred in (~a&~b,~a&b,a&~b,a&b,a^b):
                        q = scores(pred)
                        # Enumerate feasible adoption sets independently.
                        opts = (q.sum() if mode=="common" else max(
                            sum(v) for v in itertools.product(*zip(base,q-clf.adoption))))
                        offer = max(offer,opts-clf.fee_)
                if mode=="scout" and level==0:
                    near = [min((v for (k,c),v in tests.items() if k==j),
                                key=lambda v:abs(v.mean()-.5)) for j in range(x.shape[1])]
                    offer = max(offer,max(scores(a^b).sum() for a,b in itertools.combinations(near,2))-
                                clf.adoption-clf.scout_fee_)
            assert row[7]==pytest.approx(offer,abs=1.e-9)
            assert row[10]==pytest.approx(offer,abs=1.e-9)
            later = {}
            for k,ix in regions.items():
                a,c,b,v,mask = rules[k]
                if mask<0:
                    logits[ix] += values[k]
                    continue
                side = ((mask>>(2*tests[a,c].astype(int)+tests[b,v]))&1).astype(bool)
                for r in (0,1):
                    child = 2*k+1+r
                    take = ix[side[ix]==r]
                    assert len(take)>=clf.min_leaf
                    if len(take)>=2*clf.min_leaf and level+1<clf.max_depth:
                        later[child] = take
                    else:
                        logits[take] += values[child]
            regions = later
    np.testing.assert_allclose(logits,clf.decision_function(x),atol=1.e-12)


def test_xor_scout_bypasses_wrong_anchor_and_branches():
    x = np.tile(list(itertools.product([0,1],repeat=5)),(200,1))
    y = (x[:,3]^x[:,4]).copy()
    # Deterministic attenuation conditional on the third bit, no main effects.
    y[(x[:,2]==0)&(np.arange(len(y))<1600)] ^= 1
    model = SharedBoost(mode="scout",max_depth=3,n_estimators=4).fit(x,y)
    plain = SharedBoost(mode="selective",max_depth=3,n_estimators=4).fit(x,y)
    assert model.levels_[0,0,11]==1 and model.rules_[0,0,4]==6
    assert np.all(model.rules_[0,1:3,0]==2)
    assert plain.rules_[0,0,0]<0
    assert model.score(x,y)>.8
    groups = np.array([0,0,1,2,3])
    ref = x[0]
    b,phi = model.explain(x[:32],reference=ref,groups=groups)
    vals = [model.decision_function(np.where(((code>>groups)&1).astype(bool),x[:32],ref))
            for code in range(16)]
    np.testing.assert_allclose(vals[0],b,atol=1.e-12)
    for j in range(4):
        direct = sum((vals[k|(1<<j)]-vals[k])/(4*comb(3,k.bit_count()))
                     for k in range(16) if not k&(1<<j))
        np.testing.assert_allclose(phi[:,j],direct,atol=1.e-12)


@pytest.mark.parametrize("kw",[dict(mode="other"),dict(logit_l2=-1.),dict(adoption=-1.),
                               dict(interaction=np.inf),dict(max_depth=11),dict(max_bins=1)])
def test_bad_options(kw):
    with pytest.raises(ValueError):
        SharedBoost(**kw).fit([[1.],[2.]],[0,1])
