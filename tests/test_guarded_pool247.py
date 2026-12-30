"""Independent enumeration and epigraph checks of the guarded logit pool."""
from itertools import combinations
import numpy as np
import pytest
from scipy.optimize import minimize

from boostpaths.guarded_paths.pool import solve,characterize,default_pairs,Adversary


def alternatives(y,k,paired):
    for n in range(0,(k*2 if paired else k)+1):
        for flips in combinations(range(len(y)),n):
            v = y.copy()
            v[list(flips)] = 1-v[list(flips)]
            if not paired or v.sum()==y.sum():
                yield v


def loss(a,y):
    return np.mean(np.logaddexp(0.,a)-a*y,axis=-1)


@pytest.mark.parametrize("paired",[True,False])
@pytest.mark.parametrize("integer",[True,False])
def test_exact_worst_labels(paired,integer):
    rng = np.random.default_rng(247)
    for k in (0,1,2,3):
        y = np.array([0,1]*4)
        scores = rng.normal(size=(8,3))
        if integer:
            scores = np.rint(scores*2.)
        for w in ((.1,.4,.5),(1.,0.,0.),(.25,.5,.25),(0.,1.,0.)):
            clean,worst,idx = characterize(scores,y,w,k,paired=paired)
            z = y.copy()
            z[idx] = 1-z[idx]
            assert len(idx)==len(set(idx)) and (not paired or z.sum()==y.sum())
            data = np.stack(list(alternatives(y,k,paired)))
            changes = loss(scores@w,data)-loss(scores[:,0],data)
            assert abs(max(changes)-worst)<1.e-12
            assert abs(clean-changes[0])<1.e-12
            assert abs(worst-(loss(scores@w,z)-loss(scores[:,0],z)))<1.e-12


@pytest.mark.parametrize("seed",range(16))
@pytest.mark.parametrize("paired",[True,False])
def test_epigraph_against_explicit_adversaries(seed,paired):
    rng = np.random.default_rng(seed)
    y = np.asarray([0,1]*5)
    scores = rng.normal(size=(10,3))*1.6
    scores[:,1:] += rng.uniform(0.,2.2)*np.sign(y-.5)[:,None]
    k = seed%3
    labels = np.stack(list(alternatives(y,k,paired)))
    def diff(w):
        return loss(scores@w[:3],labels)-loss(scores[:,0],labels)
    # Epigraph formulation with one inequality per explicitly generated labeling.
    opt = minimize(lambda v:v[-1],[1.,0.,0.,0.],method="SLSQP",
                   bounds=[(0.,1.)]*3+[(None,None)],
                   constraints=[dict(type="eq",fun=lambda v:v[:3].sum()-1.),
                                dict(type="ineq",fun=lambda v:v[-1]-diff(v))],
                   options=dict(ftol=1.e-12,maxiter=300))
    assert opt.success
    solution = solve(scores,y,k,paired=paired)
    assert solution.lower<=opt.fun+1.e-9
    assert abs(solution.worst-opt.fun)<2.e-8
    assert solution.gap<=1.e-10 and solution.worst<=0
    assert abs(max(diff(np.asarray(solution.weights)))-solution.worst)<1.e-12


def test_a_mixture_can_win_when_neither_ray_can_move():
    # The worst case can only attack one positive at a time.
    y = np.r_[np.ones(6),np.zeros(6)]
    logits = np.zeros((12,3))
    logits[:3,1] = [3.,1.,1.]
    logits[3:6,2] = [3.,1.,1.]
    for j in (1,2):
        edge = solve(logits[:,[0,j,j]],y,1)
        assert edge.weights==(1.,0.,0.)
    best = solve(logits,y,1)
    assert best.worst<-.01 and abs(best.weights[1]-best.weights[2])<1.e-7
    assert solve(logits,y,2).worst>=best.worst


def test_budget_scaling_and_numerical_pathologies():
    assert default_pairs([0,1]*80)==3
    assert default_pairs([0]*100+[1])==1
    assert default_pairs([0]*100)==0
    y = np.asarray([1,0]*8)
    f = np.tile([900.,900.,900.],(16,1))
    assert solve(f,y).weights==(1.,0.,0.)
    f[1::2,1:] = -900.
    for q in (0,1,7,8):
        s = solve(f,y,q)
        assert s.worst<=0 and s.gap<1.e-9
    for bad in (np.nan,np.inf,-np.inf):
        with pytest.raises(ValueError):
            solve(f*bad,y,1)
    for budget in (False,-1,1.5,9):
        with pytest.raises(ValueError):
            solve(f,y,budget)
    with pytest.raises(ValueError):
        characterize(f,y,[.7,.1,.1],1)
    with pytest.raises(ValueError):
        solve(f,y,tol=0.)
    with pytest.raises(ValueError):
        solve(f[:,:2],y)
    with pytest.raises(ValueError):
        Adversary(y,1).witness(np.zeros(7))
    with pytest.raises(ValueError):
        default_pairs([0,2])
