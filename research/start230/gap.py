"""Training-only primal/dual audit. Independent tridiagonal solves via SciPy."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import argparse
import json

import numpy as np
from scipy.linalg import solveh_banded
from scipy.optimize import brentq
from scipy.special import entr, expit

from boostpaths.main_effects.smooth import fit_start
from boostpaths.scale_paths.trajectory import prepare
from .run import CompactBoostSix, OUT, jobs, prior, source, transfer

DEST = OUT/"optimality.jsonl"


def certificate(grid, y, bias, effects, mode):
    """Bound the primal optimization error, for joint optimization of all columns."""
    n = len(y)
    f = np.full(n,bias)
    for x,b in zip(grid,effects,strict=True):
        f += b[x]
    total = int(y.sum())
    if not 0<total<n:
        raise ValueError("Both classes required for a finite balancing shift")
    shift = brentq(lambda z:float(expit(f+z).sum()-total),-max(f)-64.,64.-min(f),xtol=1.e-14)
    q = expit(f+shift)
    balance = abs(float(q.sum())-total)/n
    entropy = float(np.sum(entr(q)+entr(1.-q)))
    dual = entropy
    logistic = np.logaddexp(0.,f)
    primal = float(np.sum(logistic-y*f))
    kl = float(np.sum(logistic-q*f))-entropy
    energy,centering,kkt = 0.,0.,0.
    for x,b in zip(grid,effects,strict=True):
        k = len(b)
        if k==1:
            # The frequency constraint leaves a singleton feasible set.
            if b[0]!=0.:
                raise ValueError("Nonzero constant effect")
            continue
        c = np.bincount(x,minlength=k).astype(float)
        h = np.bincount(x,weights=q-y,minlength=k)
        rho = 4.*(k-1) if mode=="smooth" and k>2 else 0.
        band = np.zeros((2,k))
        band[0] = 4.
        band[0,1:] += rho
        band[0,:-1] += rho
        band[1,:-1] = -rho
        u,w = solveh_banded(band,np.column_stack([h,c]),lower=True).T
        multiplier = (c@u)/(c@w)
        v = u-multiplier*w
        # The minimizer in the Lagrangian is -v. Apply Q explicitly
        # via adjacent differences, independently of the band solver.
        qv = 4.*v
        qv[:-1] -= rho*np.diff(v)
        qv[1:] += rho*np.diff(v)
        kkt = max(kkt,float(np.max(np.abs(qv-h+multiplier*c)))/n)
        centering = max(centering,abs(c@b)/n,abs(c@v)/n)
        primal += .5*(4.*(b@b)+rho*np.sum(np.diff(b)**2))
        dual -= .5*(v@h)
        z = b+v
        energy += .5*(4.*(z@z)+rho*np.sum(np.diff(z)**2))
    gap = (primal-dual)/n
    if max(balance,centering,kkt)>1.e-10 or abs(gap-(kl+energy)/n)>1.e-10 or kl/n< -1.e-11:
        raise ArithmeticError((balance,centering,kkt,gap,kl/n,energy/n))
    return dict(n=n,primal=primal/n,dual=dual/n,gap=gap,kl=kl/n,energy=energy/n,
                shift=shift,balance=balance,center=centering,kkt=kkt)


def recalc(job):
    t,s,o = job
    if o is None:
        data,_ = transfer.panel.load(t)
        reduced,meta = transfer.bench.design(data,t,s)
        stamp = meta["training_hash"]
    else:
        _,_,reduced,ix,_ = prior.prior.inputs(t,s,o)
        stamp = source.digest(ix,*reduced[4:6])
    x,y,_,_,_,val,_ = reduced
    train,_ = CompactBoostSix(random_state=s)._split(y,val)
    encoded = prepare(x[train],96)
    result = []
    for mode in ("ridge","smooth"):
        b,effects,trace = fit_start(encoded,y[train],mode)
        row = certificate(encoded[0],y[train],b,effects,mode)
        if abs(row["primal"]-trace["loss"][-1]/len(train))>1.e-10:
            raise ArithmeticError((job,mode))
        result.append(dict(task=t,seed=s,model=mode,training_hash=stamp,**row))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--build",action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for pair in pool.map(recalc,jobs()) for r in pair]
    if [(r["task"],r["seed"],r["model"]) for r in rows]!=[
            (t,s,m) for (t,s,_),m in product(jobs(),("ridge","smooth"))]:
        raise ValueError("Order")
    data = b"".join((json.dumps(r,sort_keys=True,allow_nan=False)+"\n").encode() for r in rows)
    if args.build:
        with DEST.open("xb") as file:
            file.write(data)
    if data!=DEST.read_bytes():
        raise ValueError("Dual calculations changed")
    print("Verified",len(rows),"training-only evaluations.")
