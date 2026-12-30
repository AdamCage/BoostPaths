from itertools import product
import numpy as np
from scipy.optimize import linprog
import pytest

from boostpaths.capped_paths.certificate import first_boundary
from boostpaths.capped_paths.model import solve
from boostpaths.capped_paths.joint import transfers, joint_boundary


@pytest.mark.parametrize("m,b",[(2,None),(3,[1.,1.,3.,1.,1.,1.]),(4,None),
                                (4,[0.,2.,3.,4.,.25,.25,3.,5.]),(4,[1.]*4+[2.]*4)])
def test_extreme_panel_matches_direct_linear_program(m,b):
    rng = np.random.default_rng(m)
    for r in (0.,.04,1./m):
        q = transfers(m,r,b)
        assert np.all(q>=-1.e-14) and np.all(q<=1./m+1.e-14)
        cond = [np.ones(2*m)]
        rhs = [1.]
        if b is not None:
            cond.append(b)
            rhs.append(np.mean(b[:m]))
        np.testing.assert_allclose(q@np.array(cond).T,np.tile(rhs,(len(q),1)),atol=1.e-12)
        for _ in range(20):
            c = rng.normal(size=2*m)
            out = linprog(c,A_eq=cond,b_eq=rhs,A_ub=[np.repeat([0.,1.],m)],
                          b_ub=[r],bounds=[(0.,1./m)]*(2*m),method="highs")
            assert out.success
            assert np.min(q@c)==pytest.approx(out.fun,abs=1.e-10)


def test_separate_guarantees_need_not_compose():
    # Balanced validation labels, identically zero calibration design except intercept.
    # Margin 1 + c - d for panel 0. Transfer lowers the constant and c coefficient.
    raw = np.zeros(2)
    x = np.zeros((2,4))
    x[:,0] = 1.
    phi = np.array([[[2.,0.,0.],[1.,1.,0.]], [[0.,0.,0.],[3.,1.,0.]]])
    a = joint_boundary(raw,[0,1],x,np.zeros(4),phi,k=1,slack=0.)
    b = joint_boundary(raw,[0,1],x,np.zeros(4),phi,k=1,slack=0.,fraction=.2)
    # Alone transfer leaves a strictly positive margin of 0.2.
    # Calibration alone costs 0.5/(1/16+1/64). Together cost below 1.1.
    assert a.lower==pytest.approx(6.4)
    assert b.upper==pytest.approx(.5*.2**2/(.2**2/16+1/64))
    assert b.upper<1.11<a.lower
    np.testing.assert_allclose(b.weights,[.8,.2])
    assert b.selected==0 and b.challenger==1 and b.gap<=1.e-12


@pytest.mark.parametrize("seed",range(6))
def test_exhaustive_joint_margin_against_independent_enumeration(seed):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=128)
    x = np.column_stack((np.ones(len(raw)),raw,rng.normal(size=(len(raw),2))))
    y = (raw+rng.normal(size=len(raw))>0.).astype(int)
    theta,_ = solve(raw,y,x)
    f = rng.normal(size=(6,5,3))
    base = np.array([-.7,.45,.6,.1,-.4,.8])
    q = transfers(3,.1,base)
    nominal = f[:3].mean(axis=0)@np.r_[1.+theta[1],theta[2:]]
    ids = np.argsort(-abs(nominal))[:2]
    off,norm = [],[]
    for w in q:
        for i,j,s in product(ids,set(range(5))-set(ids),[1,-1]):
            z = sum(a*(np.sign(nominal[i])*v[i]-s*v[j]) for a,v in zip(w,f))
            off.append(z[0]-1.e-10)
            norm.append(np.r_[0.,z])
    a = first_boundary(raw,y,x,off,norm)
    b = joint_boundary(raw,y,x,theta,f,fraction=.1,baseline=base,k=2)
    assert abs(a.upper-b.upper)<1.e-9 and abs(a.lower-b.lower)<1.e-9
    assert b.lower<=b.upper and b.contrasts==len(off) and b.gap<1.e-10
    assert abs(b.weights@base-base[:3].mean())<1.e-12
    assert b.weights[3:].sum()<.1+1.e-13


def test_transfer_rejections_and_constant_case():
    for m,r,b in [(0,0,None),(1,-.1,None),(3,.4,None),(2,.05,[0,1]),(1,.1,[0,np.nan])]:
        with pytest.raises(ValueError):
            transfers(m,r,b)
    phi = np.zeros((8,5,3))
    b = joint_boundary(np.zeros(2),[0,1],np.zeros((2,4)),np.zeros(4),phi)
    assert b.upper==0
