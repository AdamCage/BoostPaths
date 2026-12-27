"""Independent dense oracle for the symmetric learner and matched-RMS paths.

Small fixtures only. Avoid the production partition, Woodbury and scoring code.
"""
from itertools import product

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import rankdata

from boostpaths import symmetric as model
from boostpaths import symmetric_kernel as kernel


def dense(ids, grad, hess, factor, strength, beta, leaves):
    z=(np.arange(leaves)[None,:]==ids[:,None]).astype(float)
    curvature=np.diag(hess)+strength*(factor@factor.T)
    matrix=z.T@curvature@z+beta*np.eye(leaves)
    return np.linalg.solve(matrix,-z.T@grad),matrix,z.T@grad


@pytest.mark.parametrize("strength,rank,leaves",list(product([0.,.07,1.,11.],[0,1,6,12],[1,8,64])))
def test_leaf_system(strength,rank,leaves):
    rng=np.random.default_rng([181,rank,leaves])
    n=36
    ids=rng.integers(0,max(leaves-2,1),n,dtype=np.int32)
    grad=rng.normal(size=n)
    hess=rng.uniform(0.,.25,n)
    hess[::3]=0.
    factor=rng.normal(size=(n,rank))/np.sqrt(n)
    if rank>=6:
        factor[:,1]=factor[:,0]
        factor[:,2]=0.
    want,matrix,linear=dense(ids,grad,hess,factor,strength,.6,leaves)
    got=kernel.leaf_values(ids,grad,hess,factor,strength,.6,leaves)
    np.testing.assert_allclose(got,want,rtol=0.,atol=2.e-12)
    np.testing.assert_allclose(matrix@got+linear,0.,rtol=0.,atol=3.e-12)
    np.testing.assert_array_equal(got[np.bincount(ids,minlength=leaves)==0],0.)


def brute_split(x,grad,draw):
    """Enumerate proposed cuts by rebuilding the groups from scratch."""
    chosen=[]
    ids=np.zeros(len(x),dtype=int)
    for trials in draw:
        best=None
        for col,selector in trials:
            levels=np.unique(x[:,col])
            if len(levels)<2:
                continue
            index=int(selector)*(len(levels)-1)//(1<<30)
            a,b=levels[index:index+2]
            cut=a*.5+b*.5
            if cut>=b or cut<a:
                cut=a
            new=ids+(1<<len(chosen))*(x[:,col]>cut)
            groups=np.unique(new)
            if len(groups)==len(np.unique(ids)):
                continue
            score=sum(grad[new==k].sum()**2/((new==k).sum()+2.) for k in groups)
            if best is None or score>best[0]+1.e-12:
                best=score,col,cut,new
        if best is None:
            break
        _,col,cut,ids=best
        chosen.append((col,cut))
    return chosen,ids


def fixture(seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(58,6))
    x[:,1]=x[:,0]
    x[:,2]=np.round(x[:,2])
    x[:,3]=0.
    x[:,4]=x[:,4]>0.
    q=rng.normal(size=(33,6))
    y=(x[:,0]+.6*x[:,4]-.4*x[:,2]+rng.normal(size=len(x))>.5).astype(float)
    return x,y,q


def test_specific_proposal_cases():
    # Identical candidate columns at training time, differing test predictions.
    x=np.array([[0.,0.,4.],[1.,1.,4.],[2.,2.,4.],[3.,3.,4.]])
    grad=np.array([.8,-.4,.4,-.8])
    xt,sizes,cuts=model.prepare(x)
    draw=np.array([[[1,0],[0,0],[2,0]],
                   [[1,(1<<30)-1],[0,0],[2,0]],
                   [[1,0],[0,0],[2,0]]],dtype=np.int64)
    chosen=np.full(3,-1,np.int32)
    values=np.full(3,0.)
    ids=np.full(len(x),-1,np.int32)
    leaves=kernel.grow_symmetric(xt,grad,sizes,cuts,draw,3,values,chosen,ids)
    assert leaves==4
    np.testing.assert_array_equal(chosen,[1,1,-1])
    np.testing.assert_allclose(values,[.5,2.5,0.],rtol=0.,atol=0.)
    np.testing.assert_array_equal(ids,[0,1,1,3])


@pytest.mark.parametrize("depth",[1,3,6])
def test_proposals_and_partitions(depth):
    x,y,_=fixture(701)
    profile=model.Profile(depth=depth,trials=8,rounds=9)
    prep=model.prepare(x)
    xt,sizes,cuts=prep
    np.testing.assert_array_equal(xt.T,x)
    gap_counts=[int(max(rankdata(col,method="dense")))-1 for col in x.T]
    np.testing.assert_array_equal(sizes,gap_counts)
    draws=model.proposals(prep,profile,122)
    np.testing.assert_array_equal(draws,model.proposals(prep,profile,122))
    assert np.all(sizes[draws[...,0]]>0) and np.all(draws[...,1]<(1<<30))
    for k,draw in enumerate(draws):
        grad=expit(np.random.default_rng(116+k).normal(size=len(x)))-y
        chosen=np.full(depth,-1,np.int32)
        values=np.zeros(depth)
        ids=np.empty(len(x),np.int32)
        dim=kernel.grow_symmetric(xt,grad,sizes,cuts,draw,profile.trials,values,chosen,ids)
        structure,expected=brute_split(x,grad,draw)
        assert dim==2**len(structure)
        assert [(j,v) for j,v in zip(chosen,values) if j>=0]==structure
        np.testing.assert_array_equal(ids,expected)


def objective(y,z):
    return np.logaddexp(0.,(1.-2.*y)*z).mean()


def replay(x,y,q,profile,draw,path,factor,strength,start,target):
    """Reconstruct every tree from current logits and invert the full system."""
    intercept=np.log((y.sum()+.5)/(len(y)-y.sum()+.5))
    z=np.full(len(y),intercept)
    test=np.full(len(q),intercept)
    tr,te=[],[]
    for t,trial in enumerate(draw):
        grad=expit(z)-y
        h=expit(z)*expit(-z) if profile.newton else np.full(len(y),.25)
        structure,ids=brute_split(x,grad,trial)
        got=[(j,v) for j,v in zip(path.splits[t],path.cuts[t]) if j>=0]
        assert got==structure
        leaves=2**len(structure)
        lam=strength if t+1>=start else 0.
        w,_,_=dense(ids,grad,h,factor,lam,profile.beta,leaves)
        rate=profile.rate
        if target is not None and t+1>=start:
            rms=np.linalg.norm(w[ids])/np.sqrt(len(y))
            rate=target[t]/rms if rms>1.e-15 else 0.
        backtracks=0
        while objective(y,z+rate*w[ids])>objective(y,z)+1.e-14:
            rate/=2.
            backtracks+=1
            assert backtracks<=40
        delta=rate*w[ids]
        z+=delta
        np.testing.assert_allclose(path.values[t,:leaves],w*rate,rtol=0.,atol=1.e-12)
        np.testing.assert_array_equal(path.values[t,leaves:],0.)
        np.testing.assert_allclose(path.stats[t],[
            np.linalg.norm(delta)/np.sqrt(len(y)),rate,objective(y,z),backtracks,leaves
        ],rtol=2.e-12,atol=2.e-12)
        index=np.zeros(len(q),dtype=int)
        for col,cut in reversed(structure):
            index=2*index+(q[:,col]>cut)
        test+=rate*w[index]
        tr.append(z.copy())
        te.append(test.copy())
    steps=np.arange(1,len(draw)+1)
    np.testing.assert_allclose(path.margins(x,steps),np.array(tr).T,rtol=0.,atol=2.e-12)
    np.testing.assert_allclose(path.margins(q,steps),np.array(te).T,rtol=0.,atol=2.e-12)


@pytest.mark.parametrize("newton",[True,False])
@pytest.mark.parametrize("depth",[2,5])
def test_dense_replay_including_both_rms_controls(newton,depth):
    x,y,q=fixture(588)
    p=model.Profile(depth=depth,rounds=9,trials=6,rate=.08,beta=1.2,newton=newton)
    prep=model.prepare(x)
    draw=model.proposals(prep,p,2801)
    f=np.random.default_rng(918).normal(size=(len(y),5))*.15
    start=4
    base=model.fit_path(prep,y,p,draw)
    penalized=model.fit_path(prep,y,p,draw,start=start,factor=f,strength=1.3)
    np.testing.assert_array_equal(base.values[:start-1],penalized.values[:start-1])
    assert np.max(abs(base.values[start-1:]-penalized.values[start-1:]))>1.e-6
    replay(x,y,q,p,draw,base,f,0.,start,None)
    replay(x,y,q,p,draw,penalized,f,1.3,start,None)
    for coeff,reference in [(0.,penalized),(1.3,base)]:
        steps=reference.margins(x,np.arange(1,p.rounds+1))
        changes=np.diff(steps,axis=1,prepend=np.full((len(y),1),reference.init))
        target=np.sqrt(np.mean(changes**2,axis=0))
        candidate=model.fit_path(prep,y,p,draw,start=start,factor=f,strength=coeff,target=target)
        replay(x,y,q,p,draw,candidate,f,coeff,start,target)
        np.testing.assert_allclose(candidate.stats[:,0],target,rtol=0.,atol=1.e-14)


def test_backtracking_and_unattainable_target():
    x=np.zeros((10,2))
    p=model.Profile(depth=2,rounds=1,trials=3)
    prep=model.prepare(x)
    draw=model.proposals(prep,p,702)
    target=np.array([10.])
    y=np.r_[np.ones(3),np.zeros(7)]
    candidate=model.fit_path(prep,y,p,draw,start=1,target=target)
    assert candidate.stats[0,3]>0 and 0<candidate.stats[0,0]<10.
    replay(x,y,x,p,draw,candidate,np.empty((10,0)),0.,1,target)
    balanced=np.arange(10)%2==0
    zero=model.fit_path(prep,balanced.astype(float),p,draw,start=1,target=target)
    np.testing.assert_array_equal(zero.values,0.)
    np.testing.assert_array_equal(zero.stats[0,:2],0.)
    assert zero.stats[0,4]==1.


@pytest.mark.parametrize("class_value",[0.,1.])
def test_degenerate_constant(class_value):
    x,_,q=fixture(51)
    p=model.Profile(rounds=7)
    prep=model.prepare(x)
    y=np.full(len(x),class_value)
    s=model.fit_path(prep,y,p,model.proposals(prep,p,9))
    np.testing.assert_array_equal(s.splits,-1)
    np.testing.assert_array_equal(s.values,0.)
    np.testing.assert_allclose(s.margins(q,[1,3,7]),np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
