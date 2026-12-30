"""Six paths with optional threshold alignment on the two screened paths."""
from numbers import Integral

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .compact_six import CompactBoostSix
from .consensus_fork import _fields
from .contrast_kernel import bin_columns
from .fork_table import coordinates
from .ladder_fork import settings
from .partition_table import _encode
from .pathcontrast import path_weights
from .ranked_routes import make, trajectory
from .ratio_boost import RatioBoost
from .regularized_subtree import stabilize
from .route_alignment import align
from .route_evidence import RouteEvidenceBoost
from .route_profiles import SHARED


def _screened(grid,sizes,coords,y,seed,length,params,model,valid,rule,mode):
    """Match the row and column draws of the SHARED Gaussian trajectories."""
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
    size = min(model.sample,len(y)//2)
    losses,trees,best = [],[],0
    stats = np.zeros(4)
    for t in range(length):
        p = expit(f)
        g,h = y-p,np.maximum(p*(1.-p),1.e-6)
        cols = rng.permutation(active)[:width]
        idx = draw.permutation(len(y))[:2*size]
        a,b = idx[:size],idx[size:]
        fraction = rule.fraction if t%rule.period==0 else 0.
        adapted = align(grid,sizes,coords,cols,a,g,h,params[1],mode) if fraction else coords
        table,ids,part = make(grid,sizes,adapted,f,y,g,h,cols,a,b,rows,[seed,t,165],
                              params,model,fraction)
        stats += part
        f += table.values[ids]
        if valid is None:
            trees.append(table)
        else:
            vf += table.predict(z,sizes)
            losses.append(np.mean(np.logaddexp(0.,vf)-target*vf))
            if losses[-1]<losses[best]:
                best = t
            if t-best>=model.patience:
                break
    return bias,trees,np.asarray(losses),stats


class AlignedRouteBoost(RouteEvidenceBoost):
    """Logistic boosting with coarse or refined sign thresholds in routing tables.

    The 'off' control exactly reproduces the shared profile. The other modes
    retain a separate coordinate map in each modified tree. Use the ordinary
    decision_function and explain methods. CompiledFork requires fixed maps.
    """
    def __init__(self, *, n_estimators=768, random_state=0, alignment="refine"):
        super().__init__(n_estimators=n_estimators,random_state=random_state,rules=SHARED)
        self.alignment = alignment

    def fit(self,X,y,*,validation_indices=None,groups=None):
        for name in ("n_estimators","random_state"):
            v = getattr(self,name)
            if isinstance(v,bool) or not isinstance(v,Integral) or v<int(name=="n_estimators"):
                raise ValueError("Invalid "+name)
        if self.alignment not in ("off","coarse","refine"):
            raise ValueError("Unknown alignment")
        x,y = validate_data(self,X,y,dtype=np.float64,order="C",ensure_min_samples=6)
        check_classification_targets(y)
        classes,y = np.unique(y,return_inverse=True)
        if len(classes)!=2:
            raise ValueError("Expected binary labels")
        groups = _fields(groups,x.shape[1])
        tr,va = CompactBoostSix(random_state=self.random_state)._split(y,validation_indices)
        paths = settings("ladder")

        def train(rows,lengths,tune):
            grid,cuts = bin_columns(x[rows],self.max_bins)
            sizes = np.array([len(c)+1 for c in cuts])
            coords = coordinates(sizes)
            valid = (_encode(x[va],cuts),y[va]) if tune else None
            result = []
            for i,(params,n,r) in enumerate(zip(paths,lengths,SHARED,strict=True)):
                opt = RatioBoost(strategy=r.strategy,prior=r.prior,scale=r.scale,second=r.second)
                args = (grid,sizes,coords,y[rows],self.random_state+i,int(n),params,opt,valid)
                if r.fraction:
                    b,trees,curve,stats = _screened(*args,r,self.alignment)
                else:
                    b,trees,curve,stats = trajectory(*args,fraction=0.,period=r.period)
                modified = sum(tree.coords is not coords for tree in trees)
                result.append(curve if tune else ((b,cuts,sizes,trees),stats,modified))
            return result

        curves = train(tr,[self.n_estimators]*6,True)
        rounds,_ = path_weights(curves,len(va))
        fits = train(slice(None),rounds,False)
        self.estimators_ = [item[0] for item in fits]
        self.pruning_stats_ = np.stack([item[1] for item in fits])
        self.aligned_counts_ = np.array([item[2] for item in fits])
        self.rules_ = SHARED
        self.classes_,self.center_ = classes,x.mean(axis=0)
        self.rounds_,self.validation_curves_ = rounds,curves
        self.validation_loss_ = np.array([c[n-1] for c,n in zip(curves,rounds,strict=True)])
        return stabilize(self,x,len(va),groups,self.allowance,self.threshold)
