"""Independent oracle for the joint prefix optimum on a small constrained problem."""
import numpy as np
import pytest
from scipy.linalg import block_diag, null_space
from scipy.optimize import minimize
from scipy.special import expit

from boostpaths.main_effects.smooth import fit_start
from boostpaths.scale_paths.trajectory import prepare
from research.start230.gap import certificate


@pytest.mark.parametrize("mode",["ridge","smooth"])
def test_dual_encloses_dense_reduced_solution(mode):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(173,5))
    x[:,1] = 4.
    x[:,3] = x[:,0]+.1*x[:,3]
    x[:,4] = x[:,4]>0.
    y = (rng.random(len(x)) < expit(x[:,0]+x[:,4]-x[:,2])).astype(int)
    encoded = prepare(x,6)
    grid,_,sizes,_ = encoded
    bias,effects,trace = fit_start(encoded,y,mode)
    row = certificate(grid,y,bias,effects,mode)
    n = len(y)
    design = [np.ones((n,1))]
    matrices = [np.zeros((1,1))]
    for k,col in zip(sizes,grid,strict=True):
        if k<2:
            continue
        z = np.eye(k)[col]
        t = null_space(z.sum(axis=0,keepdims=True))
        d = np.diff(np.eye(k),axis=0)
        q = 4*np.eye(k)+(4*(k-1) if mode=="smooth" and k>2 else 0)*d.T@d
        matrices.append(t.T@q@t)
        design.append(z@t)
    a = np.column_stack(design)
    q = block_diag(*matrices)
    def objective(b):
        f = a@b
        return np.logaddexp(0.,f).sum()-y@f+.5*b@q@b
    def gradient(b):
        return a.T@(expit(a@b)-y)+q@b
    res = minimize(objective,np.zeros(a.shape[1]),method="BFGS",jac=gradient,tol=1.e-8)
    assert np.linalg.norm(res.jac)<5.e-6
    assert row["dual"]-1.e-12<=res.fun/n<=row["primal"]+1.e-12
    assert abs(row["primal"]-trace["loss"][-1]/n)<1.e-13
    assert abs(row["gap"]-row["energy"]-row["kl"])<1.e-12
    # Evaluate the certificate on the optimizer found in the reduced space.
    beta = []
    offset = 1
    for k,col in zip(sizes,grid,strict=True):
        basis = null_space(np.eye(k)[col].sum(axis=0,keepdims=True))
        beta.append(basis@res.x[offset:offset+k-1])
        offset += k-1
    best = certificate(grid,y,res.x[0],beta,mode)
    assert abs(best["gap"])<1.e-11


def test_constant_field_and_unbalanced_class():
    x = np.ones((100,2))
    y = np.arange(100)==0
    z = prepare(x,96)
    beta = [np.array([0.]),np.array([0.])]
    r = certificate(z[0],y,np.log(1./99.),beta,"smooth")
    assert abs(r["gap"])<1.e-13
    with pytest.raises(ValueError,match="Both classes"):
        certificate(z[0],np.zeros(len(y)),0.,beta,"smooth")
