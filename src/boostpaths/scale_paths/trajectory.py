"""Independent paths. The local prior changes the step without changing the table API."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from ..bit_screen import screened
from ..contrast_kernel import bin_columns
from ..fork_table import ARITY, ForkTable, coordinates, dictionary
from ..fork_kernel import features, grow, leaves
from ..ladder_fork import settings
from ..partition_table import _encode
from ..pathcontrast import path_weights
from ..ratio_kernel import ratio
from ..route_alignment import align
from ..route_profiles import SHARED
from .kernel import estimate


@dataclass(frozen=True)
class Recipe:
    slot: int
    power: float = .5
    scale: bool = False
    nested: bool = True
    bins: int = 96
    prior: float | None = None
    rate: float | None = None
    draws: float = .5
    penalty: float | None = None


def prepare(x,bins):
    grid,cuts = bin_columns(x,bins)
    sizes = np.array([len(c)+1 for c in cuts])
    coords = coordinates(sizes)
    return grid,cuts,sizes,coords


def _step(grid,sizes,coords,f,y,g,h,cols,a,rows,key,spec,fraction):
    slot = spec.slot
    shape,ridge,rate,penalty,shared,nominal,joint = settings("ladder")[slot]
    rule = SHARED[slot]
    prior = rule.prior if spec.prior is None else spec.prior
    rate = rate if spec.rate is None else spec.rate
    penalty = penalty if spec.penalty is None else spec.penalty
    if not joint or not fraction:
        tests,masks,dims = dictionary(cols,sizes,key,"surface" if joint else "axis")
    else:
        tests,masks,dims = screened(grid,coords,cols,sizes,a,g,h,key,ridge,fraction)
    if len(tests):
        proposals = features(grid,coords,a,tests)
        nodes,routes,fan = grow(proposals,dims,tests,masks,5,g[a],h[a],
                                np.asarray(shape,dtype=np.int64),ridge,penalty,shared,nominal,
                                rule.second,.5*penalty*np.log1p(len(tests)))
    else:
        nodes = np.empty((0,5),np.int32)
        routes = np.empty((0,31),np.uint8)
        fan = np.empty(0,np.int64)
    ids = leaves(grid,coords,nodes,routes,fan)
    if rule.strategy=="gaussian":
        step,q,active,z = estimate(ids,fan,g,h,ridge,spec.power,prior,spec.scale,spec.nested)
    elif rule.strategy=="reuse":
        step,q,active,z = ratio(ids,fan,f,y,g,h,a,a,rows,ridge,spec.power,prior,rule.scale)
    else:
        raise ValueError("Unsupported path")
    step *= rate*min(1.,4./max(4.,abs(step.min()),abs(step.max())))
    q = q[active]
    stats = np.array([len(q),q.sum(),(q<.5).sum(),z])
    fields = np.array(sorted({int(v) for node in nodes for v in node[1:1+ARITY[node[0]]]}),np.int64)
    return ForkTable(nodes,routes,fan,step,fields,coords),ids,stats


def train(encoded,y,seed,length,spec,valid=None,*,return_margin=False):
    """The validation part is scored after each update, then used only to stop the path."""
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
    rows = np.arange(len(y))
    size = min(24576,int(spec.draws*len(y)))
    losses,trees,best = [],[],0
    stats = np.zeros(4)
    for t in range(length):
        p = expit(f)
        g,h = y-p,np.maximum(p*(1.-p),1.e-6)
        cols = rng.permutation(active)[:width]
        a = draw.permutation(len(y))[:size]
        fraction = rule.fraction if t%rule.period==0 else 0.
        adapted = align(grid,sizes,coords,cols,a,g,h,settings("ladder")[spec.slot][1],"refine") if fraction else coords
        table,ids,part = _step(grid,sizes,adapted,f,y,g,h,cols,a,rows,[seed,t,165],spec,fraction)
        stats += part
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
        return (bias,cuts,sizes,trees),stats,sum(t.coords is not coords for t in trees)
    curve = np.asarray(losses)
    n = int(path_weights([curve],len(target))[0][0])
    margin = None
    if return_margin:
        margin = predict((bias,cuts,sizes,trees[:n]),z)
    return curve,n,margin


def predict(path,grid):
    bias,_,sizes,trees = path
    f = np.full(grid.shape[1],bias)
    for t in trees:
        f += t.predict(grid,sizes)
    return f


def select(encoded,y,x_val,y_val,seed,length,spec,*,return_margin=False):
    z = _encode(x_val,encoded[1])
    return train(encoded,y,seed,length,spec,(z,y_val),return_margin=return_margin)
