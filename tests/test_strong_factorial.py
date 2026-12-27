"""Independent checks for research/strong/factorial.py in env/regularization."""
import itertools
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.special import expit


@pytest.fixture(scope="module")
def module():
    pytest.importorskip("numba")
    pytest.importorskip("pandas")
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"/"strong"))
    import factorial
    return factorial


def reference(x,y,query,depth,newton,random_cut,draws,initial,steps):
    """Enumerate training subsets directly and descend recursively."""
    both=np.vstack((x,query))
    z=np.full(len(both),initial)
    count=0
    snapshots=[]
    counts=[]

    def score(i):
        return g[i].sum()**2 / (2*(3+h[i].sum()))

    def visit(indices,node,level):
        nonlocal count
        rows=indices[indices<len(y)]
        best=score(rows)
        choice=None
        if level<depth and len(rows)>=12:
            for j in range(x.shape[1]):
                values=np.unique(x[rows,j])
                if len(values)==1:
                    continue
                if random_cut:
                    cuts=[values[0]+u[node,j]*(values[-1]-values[0])]
                else:
                    cuts=(values[:-1]+values[1:])/2.
                for cut in cuts:
                    left=rows[x[rows,j]<=cut]
                    right=rows[x[rows,j]>cut]
                    if min(len(left),len(right))<6:
                        continue
                    q=score(left)+score(right)
                    if q>best+1.e-12:
                        choice=(j,cut)
                        best=q
        if choice is None:
            z[indices] -= .1*g[rows].sum()/(3.+h[rows].sum())
        else:
            count+=1
            j,cut=choice
            mask=both[indices,j]<=cut
            visit(indices[mask],node*2+1,level+1)
            visit(indices[~mask],node*2+2,level+1)

    for t,u in enumerate(draws,1):
        p=expit(z[:len(y)])
        g=p-y
        h=p*(1-p) if newton else np.full(len(p),.25)
        visit(np.arange(len(z)),0,0)
        if t in steps:
            snapshots.append(z.copy())
            counts.append(count)
    return np.array(snapshots),np.array(counts)


@pytest.mark.parametrize("depth,newton,random_cut",list(itertools.product([2,6],[0,1],[0,1])))
def test_path_and_query_isolation(module,depth,newton,random_cut):
    rng=np.random.default_rng(283)
    x=rng.normal(size=(90,5))
    x[:,1]=x[:,0]
    x[:,2]=np.round(x[:,2])
    x[:,3]=0.
    y=(x[:,0]+x[:,4]+rng.normal(size=90)>0).astype(float)
    q=rng.normal(size=(24,5))
    steps=np.array([1,4,7])
    order=np.ascontiguousarray(np.argsort(x.T,axis=1,kind="stable"))
    draws=rng.random((7,63,x.shape[1]))
    a=.12
    z,d=reference(x,y,q,depth,newton,random_cut,draws,a,steps)
    args=(order,depth,newton,random_cut,draws,a,steps)
    train,test,count=module.fit_path(x,y,q,*args)
    np.testing.assert_array_equal(d,count)
    np.testing.assert_allclose(z,np.hstack([train,test]),rtol=0.,atol=2.e-14)
    train2,test2,count2=module.fit_path(x,y,np.vstack([q,100*q]),*args)
    np.testing.assert_array_equal(count,count2)
    np.testing.assert_array_equal(train,train2)
    np.testing.assert_array_equal(test,test2[:,:len(q)])


def test_ties_minimum_and_prefix(module):
    from boostpaths.direction import DirectionBoost
    x=np.repeat(np.eye(3),6,axis=0)
    x=np.column_stack([x[:,0],x[:,0]])
    y=np.r_[np.zeros(6),np.ones(12)]
    q=np.array([[0.,1.],[1.,0.]])
    test,info=module.predict(x,y,q,12)
    model=DirectionBoost(strength=0,rounds=256).fit(x,y)
    assert model.trees_[0].splits==((0,0,.5),)
    np.testing.assert_allclose(test[:,[0,4]],model.predict_prefixes(q,[64,256]),rtol=0.,atol=2.e-13)
    assert info[0]["splits"]==sum(len(v.splits) for v in model.trees_[:64])
    assert info[4]["splits"]==sum(len(v.splits) for v in model.trees_)
