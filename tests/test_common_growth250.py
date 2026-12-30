"""Direct score oracle, path identity, and original-field Shapley checks."""
import itertools
from math import comb
from sklearn.base import clone
import numpy as np
import pytest

from boostpaths.shared_paths import SharedBoost
from boostpaths.common_paths import TemplateBoost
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
    a = SharedBoost(mode="common",**cfg).fit(*train,eval_set=valid)
    b = TemplateBoost(mode="common",**cfg).fit(*train,eval_set=valid)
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


@pytest.mark.parametrize("mode",["common","corners","parity","template","free"])
@pytest.mark.parametrize("seed",range(5))
def test_whole_level_against_direct_predicates(seed,mode):
    rng = np.random.default_rng(42+seed)
    x = rng.normal(size=(512,4))
    x[:,1] = np.round(x[:,1])
    y = (((x[:,1]>0.)^(x[:,2]>0.))&(x[:,0]>-.4))|(x[:,3]>.9)
    y ^= rng.random(len(x))<.12
    y = y.astype(int)
    clf = TemplateBoost(mode="template" if mode=="free" else mode,n_estimators=3,max_depth=4,max_bins=6,min_leaf=5,
                      l2=2.,interaction=.08,edit_cost=0. if mode=='free' else .25).fit(x,y)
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
            anchor = (int(row[1]),int(row[2]))
            a = tests[anchor]
            assert ranks[anchor].sum()==pytest.approx(best)
            for (j,_),b in tests.items():
                if j==anchor[0]:
                    continue
                q = [scores(pred) for pred in (~a&~b,~a&b,a&~b,a&b,a^b,a,b)]
                masks = (1,2,4,8,6,12,10)
                templates = [4] if mode=="parity" else range(4 if mode=="corners" else 5)
                for code in templates:
                    if mode in ("template","free"):
                        d = [(masks[code]^w).bit_count() for w in masks]
                        costs = np.asarray([min(v,4-v)*clf.edit_cost for v in d])
                        opts = (np.array(q)-costs[:,None]).max(0).sum()
                    else:
                        opts = q[code].sum()
                    offer = max(offer,opts-clf.fee_)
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


@pytest.mark.parametrize("price",[0.,.1,2.,5.,500.])
def test_envelope_all_truth_tables(price):
    from boostpaths.common_paths.kernel import MASKS,_edits,_envelope
    rng = np.random.default_rng(535)
    for i,mask in enumerate(MASKS):
        for j,w in enumerate(MASKS):
            d = (mask^w).bit_count()
            assert _edits(i,j)==min(d,4-d)
    for _ in range(100):
        q = rng.uniform(0.,100.,size=7)
        expected = [max(v-price*min((mask^w).bit_count(),(mask^w^15).bit_count())
                        for v,w in zip(q,MASKS)) for mask in MASKS[:5]]
        np.testing.assert_allclose(_envelope(*q,price),expected)


@pytest.mark.parametrize("price",[0.,.1,2.])
def test_local_edits_and_repeated_fields(price):
    rng = np.random.default_rng(891)
    x = rng.normal(size=(1300,5))
    a,b,c = (x[:,i]>0 for i in range(3))
    y = (np.where(c,a^b,a&b)^(rng.random(len(x))<.1)).astype(int)
    model = TemplateBoost(edit_cost=price,max_depth=5,n_estimators=24,interaction=.1).fit(x,y)
    assert model.levels_[:,:,11].sum()>0
    assert np.all(model.levels_[:,:,12]<=2*model.levels_[:,:,11])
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


@pytest.mark.parametrize("kw",[dict(mode="other"),dict(logit_l2=-1.),dict(edit_cost=-1.),
                               dict(interaction=np.inf),dict(max_depth=11),dict(max_bins=1)])
def test_bad_options(kw):
    with pytest.raises(ValueError):
        TemplateBoost(**kw).fit([[1.],[2.]],[0,1])


def test_constant_features_and_single_column():
    x = np.arange(120).reshape(-1,1)
    y = (x[:,0]>60).astype(int)
    for matrix in (x, x*0):
        m = TemplateBoost(n_estimators=5).fit(matrix,y)
        assert not m.levels_[:,:,9].any()
        assert np.isfinite(m.decision_function(matrix)).all()
