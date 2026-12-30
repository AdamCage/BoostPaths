"""244. Matched exact substitution games and robustness to changing the reference."""
from math import isfinite

from research.canopy243 import run as old
from research.horizon244 import trees
from boostpaths.horizon_paths import ReferencePanel, margin_radius
import numpy as np


SLACK = 1.e-10
RADII = (0.,.025,.05,.1,.25,.5,1.)


def _check_hit(panel,phi,hit):
    """Check a numerical attaining vertex or edge against an exact scalar dual."""
    if not isfinite(hit.distance):
        if hit.distance!=np.inf or hit.weights is not None:
            raise ValueError("Invalid infinite radius")
        return 0.,0
    q,m = hit.weights,panel.m
    i,j = hit.selected,hit.outside
    signed = np.sign(phi[:m,i].mean())
    h = signed*phi[:,i]-hit.direction*phi[:,j]-SLACK
    base = panel.base if panel.fixed else np.zeros(len(phi))
    if (q is None or min(q)<-1.e-12 or max(q)>1./m+1.e-12 or
            abs(q.sum()-1.)>1.e-12 or abs(q[m:].sum()-hit.distance)>1.e-12 or
            abs(q@base-base[:m].mean())>1.e-9 or q@h>1.e-9 or
            np.sum((q>1.e-10)&(q<1./m-1.e-10))>2+int(panel.fixed)):
        raise ValueError("Invalid reference witness")
    if hit.distance==0.:
        return 0.,0
    dual = margin_radius(h,base,m)
    if dual.radius is None:
        raise ValueError("Numerical hit without a dual match")
    error = abs(float(dual.radius)-hit.distance)
    if error>1.e-8:
        raise ValueError("Incompatible primal and dual radii")
    return error,dual.probes


def _radii(base,values,fixed):
    panel = ReferencePanel(base,4,fixed=fixed)
    d,errors,calls = [],[],[]
    for block in values.transpose(1,0,2):
        hit = panel.boundary(block,k=3,slack=SLACK)
        gap,it = _check_hit(panel,block,hit)
        errors.append(gap)
        calls.append(it)
        d.append(hit.distance)
    counts = [sum(v>r+1.e-12 for v in d) for r in RADII]
    return np.array(d),dict(stable=counts,capped=float(np.minimum(d,1.).sum()),
                            vertices=len(panel.vertices),edges=len(panel.edges),
                            max_dual_error=float(max(errors)),probes=sum(calls),
                            dual_checks=sum(i>0 for i in calls))


def measure(key,model,native,pack,common):
    task,s,name = key
    x,_,test,_,_,_,groups = pack
    if not np.array_equal(groups,np.arange(x.shape[1])):
        raise ValueError("This audit requires one numeric column per group")
    d = old.match.design(task,x,test,groups)
    sample = test[:32]
    refs = x[np.r_[d.background,d.reserve]]
    fun = (trees.prepare(name,native) if name in old.LIBS else
           lambda sample,ref:model.explain(sample,reference=ref,groups=groups))
    parts = [fun(sample,ref) for ref in refs]
    base = np.array([b for b,_ in parts])
    values = np.stack([a for _,a in parts])
    mean = values[:4].mean(axis=0)
    if values.shape!=(8,32,len(groups)) or not np.isfinite(values).all():
        raise ValueError("Invalid coefficient tensor")
    f = model.decision_function(sample)
    base_error = float(np.max(np.abs(base-model.decision_function(refs))))
    error = float(np.max(np.abs(base[:,None]+values.sum(axis=2)-f)))
    if not np.isfinite([base_error,error]).all() or max(error,base_error)>(
            5.e-4 if name=="xgboost" else 1.e-8):
        raise ValueError(("Native and extracted scores",key,error,base_error))
    a = old.match
    top = a.triples(mean)
    size,active = a.compactness(mean)
    digest = old.source.digest(mean)
    if name in old.MODES and (common["native_top"]!=top.tolist() or
            common["native_size"]!=size or common["native_hash"]!=digest):
        raise ValueError("Canopy explanation mismatch")
    approx = a.agreement(common["top"],top)
    half = a.agreement(a.triples(values[:2].mean(axis=0)),a.triples(values[2:4].mean(axis=0)))
    other = a.agreement(top,a.triples(values[4:].mean(axis=0)))
    changes = a.a.deletion(model.decision_function,f,sample,x,d,mean)
    points,_,_ = a.a.mask_scores(changes)
    free,moving = _radii(base,values,False)
    cal,fixed = _radii(base,values,True)
    if np.any(free>cal+1.e-8):
        raise ValueError("Fixed baseline should never reduce stability")
    return dict(task=task,seed=s,model=name,hash=digest,design=common["design"],
                game_hash=old.source.digest(base,values,changes),top=top.tolist(),size_sum=size,
                active=active,mask_points=round(points*4096),error=error,base_error=base_error,
                half_hits=half[0],reserve_hits=other[0],reserve_signed=other[1],
                approx_hits=approx[0],approx_signed=approx[1],moving=moving,fixed=fixed)
