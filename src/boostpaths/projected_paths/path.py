"""Trajectory with projected common effects on parent-specific branch maps."""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit

from ..scale_paths.trajectory import (Recipe, SHARED, settings, dictionary, screened, features,
                                      align, ForkTable, ARITY, leaves, path_weights, predict)
from ..fork_kernel import grow
from ..scale_paths.kernel import estimate
from .kernel import integrate, proposals as project_histogram


@dataclass(frozen=True)
class Projected(Recipe):
    slot: int = 1
    scale: bool = True
    basis: str = "code"
    free: bool = True


def step(grid,sizes,coords,g,h,cols,a,key,spec,fraction):
    slot = spec.slot
    shape,ridge,rate,penalty,shared,nominal,joint = settings("ladder")[slot]
    prior = SHARED[slot].prior
    if not joint or not fraction:
        tests,masks,dims = dictionary(cols,sizes,key,"surface" if joint else "axis")
    else:
        tests,masks,dims = screened(grid,coords,cols,sizes,a,g,h,key,ridge,fraction)
    if len(tests):
        proposals = features(grid,coords,a,tests)
        nodes,routes,fan = grow(proposals,dims,tests,masks,5,g[a],h[a],
                                np.asarray(shape,dtype=np.int64),ridge,penalty,shared,nominal,
                                False,.5*penalty*np.log1p(len(tests)))
    else:
        nodes = np.empty((0,5),np.int32)
        routes = np.empty((0,31),np.uint8)
        fan = np.empty(0,np.int64)
    ids = leaves(grid,coords,nodes,routes,fan)
    if spec.basis=="local":
        v,q,active,z = estimate(ids,fan,g,h,ridge,spec.power,prior,True,True)
        common = np.zeros(len(fan))
    else:
        if spec.basis=="labels":
            hist,dims = np.empty((0,0)),np.empty(0,np.int64)
        else:
            hist,dims = project_histogram(grid,sizes,coords,nodes,fan,ids,g,h,a,
                                         1 if spec.basis=="code" else 2)
        v,q,active,z,common,_ = integrate(ids,fan,g,h,ridge,spec.power,prior,hist,dims,
                                         spec.basis=="labels",spec.free)
    v *= rate*min(1.,4./max(4.,abs(v.min()),abs(v.max())))
    q = q[active]
    stats = np.array([len(q),q.sum(),(q<.5).sum(),z])
    fields = np.array(sorted({int(v) for node in nodes for v in node[1:1+ARITY[node[0]]]}),np.int64)
    return ForkTable(nodes,routes,fan,v,fields,coords),ids,stats,common


def train(encoded,y,seed,length,spec,valid=None,*,return_margin=False):
    if (spec.slot not in (1,5) or not spec.scale or not spec.nested or spec.prior is not None
        or spec.penalty is not None or spec.rate is not None or spec.basis not in ("local","labels","code","prototype")
        or type(spec.free) is not bool):
        raise ValueError("Invalid projected path recipe")
    grid,cuts,sizes,coords = encoded
    rule = SHARED[spec.slot]
    bias = float(np.log((y.sum()+.5)/((1.-y).sum()+.5)))
    f = np.full(len(y),bias)
    if valid is not None:
        z,target = valid
        vf = np.full(len(target),bias)
    active = np.flatnonzero(sizes>1)
    width = min(24,max(min(6,len(active)),int(np.ceil(.85*len(active)))))
    rng = np.random.default_rng(seed)
    draw = np.random.default_rng([seed,189])
    size = min(24576,int(spec.draws*len(y)))
    losses,trees,best = [],[],0
    stats = np.zeros(4)
    posterior = np.zeros(4)
    for t in range(length):
        p = expit(f)
        g,h = y-p,np.maximum(p*(1.-p),1.e-6)
        cols = rng.permutation(active)[:width]
        a = draw.permutation(len(y))[:size]
        fraction = rule.fraction if t%rule.period==0 else 0.
        adapted = align(grid,sizes,coords,cols,a,g,h,settings("ladder")[spec.slot][1],"refine") if fraction else coords
        table,ids,part,w = step(grid,sizes,adapted,g,h,cols,a,[seed,t,165],spec,fraction)
        stats += part
        posterior[:len(w)] += w
        f += table.values[ids]
        if valid is None or return_margin:
            trees.append(table)
        if valid is not None:
            vf += table.predict(z,sizes)
            losses.append(np.mean(np.logaddexp(0.,vf)-target*vf))
            if losses[-1]<losses[best]:
                best = t
            if t-best>=50:
                break
    if valid is None:
        return (bias,cuts,sizes,trees),stats,sum(t.coords is not coords for t in trees),posterior/length
    curve = np.asarray(losses)
    n = int(path_weights([curve],len(target))[0][0])
    margin = None
    if return_margin:
        margin = predict((bias,cuts,sizes,trees[:n]),z)
    return curve,n,margin
