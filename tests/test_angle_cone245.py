"""Cross-check selected-axis upper certificates on binary geometry."""
from dataclasses import replace
from math import sqrt
import numpy as np
import pytest

from research.angle245.cone import check, selected


@pytest.mark.parametrize("residual,free,constrained",[
    (False,(sqrt(67)-1)/33,(7+sqrt(313))/132),
    (True,.25,(2+sqrt(37))/33)])
def test_equal_cells(residual,free,constrained):
    x,y,v = np.eye(3)
    a,b,r = x/sqrt(3),(x+y+v)/sqrt(11),y/sqrt(3)
    assert selected(a,b,residual=residual).bound==pytest.approx(free)
    cert = selected(a,b,[r],residual=residual)
    assert cert.bound==pytest.approx(constrained)
    assert abs(r@cert.gradient)==pytest.approx(a@cert.gradient)
    assert cert.bound<free
    with pytest.raises(ValueError):
        check(replace(cert,positive=np.zeros_like(cert.positive)),a,b,[r],residual=residual)


def project(h,bit,reg):
    x = np.sqrt(h)*(bit-np.average(bit,weights=h))
    return x/sqrt(x@x+reg)


@pytest.mark.parametrize("residual",[True,False])
def test_valid_primal_and_dual_at_random_tables(residual):
    rng = np.random.default_rng(245121)
    for i in range(24):
        x = rng.integers(2,size=(4,16))
        x[:,:4] = np.eye(4,dtype=int)
        h = rng.uniform(.02,.25,16)
        reg = rng.uniform(.3,6.)
        a,*r = [project(h,col,reg) for col in x]
        b = project(h,x[0]^x[1] if i%2 else x[0]*x[1],reg)
        prev = np.inf
        for n in range(4):
            cert = selected(a,b,r[:n],residual=residual)
            assert cert.bound<=prev+1.e-10
            prev = check(cert,a,b,r[:n],residual=residual)
            # Directly sample feasible gradients in addition to the matrix audit.
            z = rng.normal(size=(16,200))
            ok = np.abs(a@z)>=np.max(np.abs(np.stack([a,*r[:n]])@z),axis=0)-1.e-12
            energy = (z*z).sum(axis=0)
            if residual:
                energy -= (a@z)**2/(a@a)
            assert np.all(((b@z)**2-(a@z)**2-prev*energy)[ok]<1.e-9)


@pytest.mark.parametrize("residual",[True,False])
def test_boundary_and_zero_optimum(residual):
    a,b,r = np.eye(3)
    zero = selected(a,b,[b],residual=residual)
    assert zero.bound==0
    assert selected(a,b,[r],residual=residual).bound==pytest.approx(1.)
    with pytest.raises(ValueError):
        check(replace(zero,negative=-np.ones_like(zero.negative)),a,b,[b],residual=residual)
    with pytest.raises(ValueError):
        selected(a,b,[a],residual=residual)
