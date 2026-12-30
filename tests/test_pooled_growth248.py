"""Independently enumerate every depth proposal, participation set and fallback."""
from itertools import product
from math import comb
import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone,is_classifier
from sklearn.exceptions import NotFittedError

from boostpaths.pooled_paths import PooledBoost


def parent(x,g,h,params,charge):
    p,axes = x.shape[1],{}
    def moments(b):
        if min(b.sum(),len(b)-b.sum())<params.min_leaf:
            return 0.,params.l2
        s = h[b].sum()/h.sum()
        return g[b].sum()-s*g.sum(),params.l2+s*(1.-s)*h.sum()
    def gain(m):
        return m[0]**2/m[1]
    for j,cuts in enumerate(params.thresholds_):
        for i,t in enumerate(cuts):
            axes[j,i] = moments(x[:,j]>t)
    best = max(axes,key=lambda j:gain(axes[j]))
    q = gain(axes[best])
    if params.mode in ("joint","rigid","delayed"):
        a = x[:,best[0]]>params.thresholds_[best[0]][best[1]]
        # Do not create pairs from an axis that could not be split.
        if q>1.e-10:
            for j,i in axes:
                if j==best[0]:
                    continue
                b = x[:,j]>params.thresholds_[j][i]
                for mask in (a&b,a&~b,~a&b,~a&~b,a^b):
                    q = max(q,gain(moments(mask))-params.fee_)
    return axes,max(0.,q-charge) if params.mode in ("axis","joint","rigid","delayed") else 0.


def exhaustive(items,rho,candidate=None):
    # Solve the full joint normal equations for each subset, with no profile
    # reduction, interval sort or clipping at the precomputed centers.
    best = sum(b for _,b in items)
    for c in items[0][0] if candidate is None else [candidate]:
        for keep in product([0,1],repeat=len(items)):
            k = sum(keep)
            if not k:
                continue
            zd = [m[c] for chosen,(m,_) in zip(keep,items) if chosen]
            if any(d==0 for z,d in zd):
                continue
            z,d = np.asarray(zd).T
            # A zero score can correspond to an inadmissible split. Such
            # a term is dominated by omitting the parent at every beta.
            if np.isinf(rho):
                opt = z.sum()**2/d.sum()
            else:
                system = np.diag(d+rho)-rho/k
                opt = z@np.linalg.solve(system,z)
            best = max(best,opt+sum(b for a,(_,b) in zip(keep,items) if not a))
    return best


@pytest.mark.parametrize("seed",range(6))
@pytest.mark.parametrize("mode",["axis","shared","pooled","joint","rigid","delayed"])
def test_full_level_oracle(seed,mode):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(380,4))
    y = (rng.random(len(x)) < expit(1.7*x[:,0]*x[:,2]+x[:,1])).astype(int)
    model = PooledBoost(4,mode=mode,max_depth=3,max_bins=7,min_leaf=6,logit_l2=.13,
                        coupling=.5+seed,exception=.33,interaction=.1)
    model.fit(x,y)
    prior = model.intercept_
    raw = np.full(len(y),prior)
    for rules,values,selected,levels in zip(model.rules_,model.values_,model.shared_,model.levels_):
        nodes = {0:np.arange(len(x))}
        g,h = y-expit(raw)-model.stabilizer_*(raw-prior),expit(raw)*expit(-raw)+model.stabilizer_
        for stat in levels:
            allowed = {k:v for k,v in nodes.items() if len(v)>=2*model.min_leaf}
            if not allowed:
                break
            charge = 0 if len(allowed)==1 else model.price_
            items = [parent(x[v],g[v],h[v],model,charge) for v in allowed.values()]
            assert stat[0]==len(allowed)
            assert stat[4]==pytest.approx(sum(b for _,b in items),abs=1.e-8)
            cut = None
            if mode=="delayed" and stat[1]>=0:
                cut = (int(stat[1]),int(stat[2]))
                assert exhaustive(items,0.,cut)==pytest.approx(exhaustive(items,0.),abs=1.e-8)
            assert stat[9]==pytest.approx(exhaustive(items,model.rho_,cut),abs=1.e-8)
            assert stat[5]<=stat[6]+1.e-8
            if mode in ("axis","joint"):
                assert stat[6]<=len(items)*charge+1.e-8
            children = {}
            check = 0.
            for k,ix in allowed.items():
                a,t,b,u,gate = rules[k]
                if a<0:
                    continue
                address = 2*(x[ix,a]>model.thresholds_[a][t])+(x[ix,b]>model.thresholds_[b][u])
                right = (gate>>address&1).astype(bool)
                leftid = 2*k+1
                children[leftid],children[leftid+1] = ix[~right],ix[right]
                assert min(right.sum(),(~right).sum())>=model.min_leaf
                s = h[ix[right]].sum()/h[ix].sum()
                z = g[ix[right]].sum()-s*g[ix].sum()
                d = model.l2+h[ix].sum()*s*(1.-s)
                jump = (values[leftid+1]-values[leftid])/model.learning_rate
                assert (1.-s)*values[leftid]+s*values[leftid+1]==pytest.approx(values[k])
                check += 2*z*jump-d*jump**2
                if selected[k]:
                    assert (a,t,gate)==(stat[1],stat[2],12)
                    if mode=="rigid":
                        assert jump==pytest.approx(stat[3])
                    else:
                        check -= model.rho_*(jump-stat[3])**2
                else:
                    check -= charge+(model.fee_ if gate!=12 else 0.)
            assert check==pytest.approx(stat[9],abs=1.e-8)
            nodes = children
        # Independently traverse this tree on each row.
        for i,row in enumerate(x):
            k = 0
            while k<len(rules) and rules[k,0]>=0:
                a,t,b,u,gate = rules[k]
                k = 2*k+1+int(gate>>(2*int(row[a]>model.thresholds_[a][t])+
                                     int(row[b]>model.thresholds_[b][u]))&1)
            raw[i] += values[k]
    np.testing.assert_allclose(raw,model.decision_function(x),rtol=0.,atol=1.e-12)


def test_xor_at_root_and_downstream_exact_game():
    x = np.tile(np.array(list(product([0.,1.],repeat=4))),(128,1))
    y = ((x[:,0]!=x[:,1])^(x[:,2]*x[:,3]>0)).astype(int)
    m = PooledBoost(6,max_depth=4).fit(x,y)
    assert m.rules_[0,0,4]==6
    assert np.any(m.rules_[0,1:3,4]>=0)
    idx = np.array([0,1,2,2])
    bits = np.arange(8)[:,None]>>idx&1
    base,phi = m.explain(x[:16],reference=x[5],groups=idx)
    assert base==pytest.approx(m.decision_function(x[5:6])[0])
    scores = m.decision_function(np.where(bits[None],x[:16,None],x[5]).reshape(-1,4)).reshape(16,8)
    exact = np.zeros_like(phi)
    for j,k in product(range(3),range(8)):
        if not k>>j&1:
            exact[:,j] += (scores[:,k+(1<<j)]-scores[:,k])/(3*comb(2,k.bit_count()))
    np.testing.assert_allclose(phi,exact,atol=1.e-12)


@pytest.mark.parametrize("kw",[dict(min_leaf=999),dict(max_bins=256),dict(max_depth=1),
                                dict(coupling=0.),dict(exception=0.)])
def test_constant_labels_and_clone(kw):
    x = np.zeros((23,2))
    y = np.array(["a","b"]*11+["b"])
    with pytest.raises(NotFittedError):
        PooledBoost().predict(x)
    m = clone(PooledBoost(10,patience=2,**kw)).fit(x,y,eval_set=(x,y))
    assert m.evaluated_==3 and m.n_estimators_==1 and is_classifier(m)
    assert (m.rules_==-1).all()
    np.testing.assert_allclose(m.predict_proba(x)[:,1],12/23)
    assert np.all(pickle.loads(pickle.dumps(m)).predict(x)=="b")


@pytest.mark.parametrize("kw",[dict(coupling=-.1),dict(logit_l2=np.nan),dict(exception=True),
                                dict(learning_rate=3.),dict(mode="absent"),dict(max_depth=11),
                                dict(interaction=-1.),dict(l2=0.)])
def test_reject(kw):
    with pytest.raises(ValueError):
        PooledBoost(**kw).fit([[1.],[2.]],[0,1])
