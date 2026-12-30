"""Direct rebinning, split isolation, and prediction identities for study 236."""
from math import log1p
import pickle

import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.contrast_paths import SubspacePathBoost
from boostpaths.feasible_paths import FeasiblePathBoost
from boostpaths.feasible_paths.model import MODES
from boostpaths.feasible_paths.search import select, screen, optimize, evidence, newton
from boostpaths.scale_paths.trajectory import prepare
from boostpaths.fast_routes import CompiledAligned
from research.conditional235.support import capacity


def direct(grid,sizes,cols,cuts,train,labels,check,contrast,cycles=2):
    """Slow reference. Reconstruct every threshold by comparisons on raw rows."""
    def measure(test):
        ids = np.sum((grid[cols]>=test[:,None]).T * (1<<np.arange(len(cols))[::-1]),axis=1)
        dim = 1<<len(cols)
        b = np.bincount(ids[check],minlength=dim)
        if capacity(b)<200:
            return -1./(1+sum(map(log1p,b)))
        n = np.bincount(ids[train],minlength=dim)
        z = np.bincount(ids[train[labels==1]],minlength=dim)
        return min(evidence(n,z)[:2]) if contrast else newton(n,z)
    answer = cuts.copy()
    value = measure(answer)
    probes,feasible = 1,int(value>=0)
    for _ in range(cycles):
        before = answer.copy()
        for u,j in enumerate(cols):
            margin = max(1,sizes[j]//8)
            start = answer[u]
            for t in range(margin,sizes[j]-margin+1):
                if t==start:
                    continue
                proposed = answer.copy()
                proposed[u] = t
                v = measure(proposed)
                probes += 1
                feasible += int(v>=0)
                if v>value+1.e-10:
                    value,answer = v,proposed
        if np.array_equal(before,answer):
            break
    return value,answer,probes,feasible


@pytest.mark.parametrize("contrast",[False,True])
@pytest.mark.parametrize("k",[2,3,4])
@pytest.mark.parametrize("rows",[215,820])
def test_histograms_against_direct_sweeps(contrast,k,rows):
    rng = np.random.default_rng([k,rows])
    sizes = np.asarray([3,5,11,2,13,16,31])
    for trial in range(5):
        grid = np.stack([rng.integers(b,size=rows,dtype=np.uint8) for b in sizes])
        cols = rng.permutation(len(sizes))[:k]
        order = rng.permutation(rows)
        train,check = order[:2*rows//3],order[2*rows//3:]
        if trial==0:
            # One confirmation cell is structurally absent for every cut.
            grid[cols[0],check] = 0
        labels = rng.integers(2,size=len(train))
        cuts = np.clip(sizes[cols]*(trial+2)//9,1,sizes[cols]-1)
        args = (grid,sizes,cols,cuts,train,labels,check,contrast)
        actual,expected = optimize(*args),direct(*args)
        np.testing.assert_array_equal(actual[1],expected[1])
        assert actual[0]==pytest.approx(expected[0],abs=1.e-11)
        assert actual[2:]==expected[2:]


def test_empty_anchor_can_move_to_supported_solution():
    # At (1,1) the two bits are identical. Moving both cuts to (2,2)
    # separates all cells. At least one coordinate can repair the start.
    grid = np.repeat(np.array([[0,1,1,2,2],[0,1,2,1,2]],dtype=np.uint8),60,axis=1)
    sizes = np.array([3,3])
    train,check = np.arange(0,300,2),np.arange(1,300,2)
    y = (grid[0,train]>=2)^(grid[1,train]>=2)
    for contrast in (False,True):
        answer = optimize(grid,sizes,np.arange(2),np.ones(2,np.int64),train,y.astype(int),check,contrast)
        assert answer[0]>100 and answer[3]>0
        np.testing.assert_array_equal(answer[1],np.array([2,2]))


@pytest.mark.parametrize("mode",MODES)
def test_confirmation_outcomes_do_not_enter_the_proposal(mode):
    rng = np.random.default_rng(16)
    x = rng.integers(2,size=(1360,21)).astype(float)
    y = (x[:,[1,2,17]].sum(1)%2).astype(int)
    enc = prepare(x,96)
    u,check = select(enc[0],enc[2],y,33,mode)
    assert sorted(u["fields"])==[1,2,17]
    a,t = screen(enc,y,33,mode)
    assert a["passed"] and t["passed"] and capacity(t["counts"])>=200
    y[check] ^= 1
    v,check2 = select(enc[0],enc[2],y,33,mode)
    assert u==v
    np.testing.assert_array_equal(check,check2)
    b,s = screen(enc,y,33,mode)
    assert not b["passed"] and not s["passed"]


@pytest.mark.parametrize("mode",MODES)
def test_infeasible_does_not_consume_a_confirmation(mode):
    x = np.repeat(np.array([[0,1],[1,0]],float),400,axis=0)
    enc = prepare(x,96)
    proposal,outcome = screen(enc,x[:,0].astype(int),901,mode)
    assert proposal["probes"]>=1 and proposal["feasible"]==0
    assert proposal["fields"]==outcome["counts"]==[] and not outcome["passed"]


@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("strong",[False,True])
def test_compiled_identity_and_unmodified_control(mode,strong):
    rng = np.random.default_rng(99)
    x = rng.normal(size=(920 if strong else 212,24))
    y = np.where(x[:,1]*x[:,2]<0,"a","b")
    z = rng.normal(size=(43,24))
    a = clone(FeasiblePathBoost(n_estimators=7,random_state=33,mode=mode)).fit(x,y)
    p = a.decision_function(z)
    if strong:
        assert a.collision_["full"]["selected"]>0
    else:
        baseline = SubspacePathBoost(n_estimators=7,random_state=33).fit(x,y)
        np.testing.assert_array_equal(p,baseline.decision_function(z))
    for model in (a,CompiledAligned().capture(a),pickle.loads(pickle.dumps(a))):
        np.testing.assert_array_equal(p,model.decision_function(z))
        groups = np.r_[np.arange(12),np.arange(12)]
        bias,phi = model.explain(z,reference=x[5],groups=groups)
        np.testing.assert_allclose(bias+phi.sum(1),p,atol=1.e-10,rtol=0.)


def test_invalid_mode():
    x = np.arange(64,dtype=float).reshape(32,2)
    with pytest.raises(ValueError,match="Invalid search"):
        FeasiblePathBoost(n_estimators=7,mode="unknown").fit(x,np.arange(len(x))%2)
