"""Search a bounded dictionary of quantized interactions and evaluate the proposed map."""
import numpy as np
from scipy.special import expit

from . import fork_kernel as kernel
from .bit_screen import screened
from .fork_table import ARITY, ForkTable, dictionary
from .ratio_kernel import ratio
from .subtree_kernel import integrate


def make(grid,sizes,coords,f,y,g,h,cols,a,b,all_rows,key,params,model,fraction=.5):
    """The proposal never reads target-dependent quantities outside a."""
    fanout,ridge,rate,penalty,pooled,nominal,joint = params
    if not joint or not fraction:
        tests,masks,dims = dictionary(cols,sizes,key,"surface" if joint else "axis")
    else:
        tests,masks,dims = screened(grid,coords,cols,sizes,a,g,h,key,ridge,fraction)
    if len(tests):
        proposals = kernel.features(grid,coords,a,tests)
        nodes,routes,fan = kernel.grow(proposals,dims,tests,masks,5,g[a],h[a],
            np.asarray(fanout,dtype=np.int64),ridge,penalty,pooled,nominal,
            model.second,.5*penalty*np.log1p(len(tests)))
    else:
        nodes = np.empty((0,5),np.int32)
        routes = np.empty((0,31),np.uint8)
        fan = np.empty(0,np.int64)
    ids = kernel.leaves(grid,coords,nodes,routes,fan)
    if model.strategy=="gaussian":
        step,q,active,z = integrate(ids,fan,g,h,ridge,.5,model.prior,True)
    else:
        score = a if model.strategy=="reuse" else b
        fit = a if model.strategy=="restricted" else all_rows
        step,q,active,z = ratio(ids,fan,f,y,g,h,a,score,fit,ridge,.5,model.prior,model.scale)
    step *= rate*min(1.,4./max(4.,abs(step.min()),abs(step.max())))
    q = q[active]
    stats = np.array([len(q),q.sum(),(q<.5).sum(),z])
    fields = np.array(sorted({int(v) for node in nodes for v in node[1:1+ARITY[node[0]]]}),np.int64)
    return ForkTable(nodes,routes,fan,step,fields,coords),ids,stats


def trajectory(grid,sizes,coords,y,seed,length,params,model,valid=None,*,fraction=.5,period=1):
    """Regenerate the ranked part once per period. Other steps use the random menu."""
    f0 = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y),f0)
    if valid is not None:
        z,target = valid
        vf = np.full(len(target),f0)
    active = np.flatnonzero(sizes>1)
    width = min(24,max(min(6,len(active)),int(np.ceil(.85*len(active)))))
    rng = np.random.default_rng(seed)
    draw = np.random.default_rng([seed,189])
    all_rows = np.arange(len(y))
    size = min(model.sample,len(y)//2)
    best,trees,losses = 0,[],[]
    stats = np.zeros(4)
    for t in range(length):
        p = expit(f)
        g,h = y-p,np.maximum(p*(1.-p),1.e-6)
        cols = rng.permutation(active)[:width]
        if model.strategy=="swap" and t%2:
            a,b = b,a
        else:
            ids = draw.permutation(len(y))[:2*size]
            a,b = ids[:size],ids[size:]
        table,ids,part = make(grid,sizes,coords,f,y,g,h,cols,a,b,all_rows,[seed,t,165],
                              params,model,fraction if t%period==0 else 0.)
        stats += part
        f += table.values[ids]
        if valid is not None:
            vf += table.predict(z,sizes)
            losses.append(np.mean(np.logaddexp(0.,vf)-target*vf))
            if losses[-1] < losses[best]:
                best = t
            if t-best >= model.patience:
                break
        else:
            trees.append(table)
    return f0,trees,np.asarray(losses),stats
