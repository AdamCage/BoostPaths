"""Likelihood-ratio pruning for mixed, locally selected routing tables."""
from numbers import Integral, Real

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from . import fork_kernel as kernel
from .compact_six import CompactBoostSix
from .consensus_fork import _fields
from .contrast_kernel import bin_columns
from .fork_table import ARITY, ForkTable, coordinates, dictionary
from .ladder_fork import LadderForkBoost, settings
from .partition_table import _encode
from .pathcontrast import path_weights
from .ratio_kernel import ratio
from .regularized_subtree import stabilize, tuning
from .subtree_kernel import integrate


STRATEGIES = ("gaussian", "reuse", "held", "swap", "restricted")


def _make(grid, sizes, coords, f, y, g, h, cols, a, b, all_rows, key, params, model):
    fanout, ridge, rate, penalty, pooled, nominal, joint = params
    tests, masks, dims = dictionary(cols, sizes, key, "surface" if joint else "axis")
    if len(tests):
        proposals = kernel.features(grid, coords, a, tests)
        nodes, routes, radices = kernel.grow(
            proposals,dims,tests,masks,5,g[a],h[a],np.asarray(fanout,dtype=np.int64),
            ridge,penalty,pooled,nominal,model.second,.5*penalty*np.log1p(len(tests)))
    else:
        nodes = np.empty((0,5),np.int32)
        routes = np.empty((0,31),np.uint8)
        radices = np.empty(0,np.int64)
    ids = kernel.leaves(grid,coords,nodes,routes,radices)
    if model.strategy == "gaussian":
        step,q,active,z = integrate(ids,radices,g,h,ridge,.5,model.prior,True)
    else:
        score = a if model.strategy == "reuse" else b
        fit = a if model.strategy == "restricted" else all_rows
        step,q,active,z = ratio(ids,radices,f,y,g,h,a,score,fit,ridge,.5,model.prior,model.scale)
    # A common multiplier preserves the curvature-metric descent direction.
    step *= rate*min(1.,4./max(4.,abs(step.min()),abs(step.max())))
    q = q[active]
    stats = np.array([len(q),q.sum(),(q<.5).sum(),z])
    fields = np.array(sorted({int(v) for node in nodes for v in node[1:1+ARITY[node[0]]]}),np.int64)
    return ForkTable(nodes,routes,radices,step,fields,coords),ids,stats


def _trajectory(grid,sizes,coords,y,seed,length,params,model,valid=None):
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
        table,ids,part = _make(grid,sizes,coords,f,y,g,h,cols,a,b,all_rows,
                               [seed,t,165],params,model)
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


class RatioBoost(LadderForkBoost):
    """Use one sample to propose increments and another to assess prunings.

    Splits are redrawn per iteration. In swap mode the two roles reverse
    on the next iteration before redrawing. The one-step likelihood ratio
    identity requires an externally fixed initial logit. Later rounds reuse
    targets through the fitted trajectory and do not provide sequential tests.
    """

    def __init__(self, *, n_estimators=768, random_state=0, strategy="held", prior=.5, scale=1.,
                 second=True, allowance=1.5, threshold=.65):
        super().__init__(n_estimators=n_estimators,random_state=random_state)
        self.strategy = strategy
        self.prior = prior
        self.scale = scale
        self.second = second
        self.allowance = allowance
        self.threshold = threshold

    def fit(self,X,y,*,validation_indices=None,groups=None):
        for name in ("n_estimators","random_state"):
            v = getattr(self,name)
            if isinstance(v,bool) or not isinstance(v,Integral) or v < int(name=="n_estimators"):
                raise ValueError("Invalid "+name)
        if (self.strategy not in STRATEGIES or type(self.second) is not bool
                or any(isinstance(v,bool) or not isinstance(v,Real) or not np.isfinite(v)
                       for v in (self.prior,self.scale))
                or not 0 < self.prior < 1 or not 0 < self.scale <= 2
                or self.strategy=="gaussian" and self.scale!=1.):
            raise ValueError("Invalid strategy or ratio parameters")
        tuning(1,1,self.slack,self.allowance,self.threshold)
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes,y = np.unique(y,return_inverse=True)
        if len(classes)!=2:
            raise ValueError("Expected binary labels")
        g = _fields(groups,x.shape[1])
        tr,va = CompactBoostSix(random_state=self.random_state)._split(y,validation_indices)
        paths = settings("ladder")

        def train(rows,lengths,tune):
            grid,cuts = bin_columns(x[rows],self.max_bins)
            sizes = np.array([len(c)+1 for c in cuts])
            coords = coordinates(sizes)
            valid = (_encode(x[va],cuts),y[va]) if tune else None
            result = []
            for i,(params,n) in enumerate(zip(paths,lengths,strict=True)):
                b,trees,curve,stats = _trajectory(grid,sizes,coords,y[rows],self.random_state+i,
                                                 int(n),params,self,valid)
                result.append(curve if tune else ((b,cuts,sizes,trees),stats))
            return result

        curves = train(tr,[self.n_estimators]*6,True)
        rounds,_ = path_weights(curves,len(va))
        losses = np.array([c[n-1] for c,n in zip(curves,rounds,strict=True)])
        fits = train(slice(None),rounds,False)
        self.estimators_ = [item[0] for item in fits]
        self.pruning_stats_ = np.stack([item[1] for item in fits])
        self.classes_,self.center_ = classes,x.mean(axis=0)
        self.rounds_,self.validation_loss_,self.validation_curves_ = rounds,losses,curves
        for key in ("field_retention_","field_energy_","field_scatter_","rms_shift_","mean_drift_"):
            self.__dict__.pop(key,None)
        return stabilize(self,x,len(va),g,self.allowance,self.threshold)
