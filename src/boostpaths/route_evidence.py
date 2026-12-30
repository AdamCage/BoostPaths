"""Six logistic paths with explicit proposal and pruning rules per path."""
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data

from .compact_six import CompactBoostSix
from .consensus_fork import _fields
from .contrast_kernel import bin_columns
from .fork_table import coordinates
from .ladder_fork import LadderForkBoost, settings
from .partition_table import _encode
from .pathcontrast import path_weights
from .ranked_routes import trajectory
from .ratio_boost import RatioBoost, STRATEGIES
from .regularized_subtree import stabilize, tuning
from .subtree import SubtreeBoost, _path


class RouteRule(NamedTuple):
    strategy: str = "held"
    fraction: float = .5
    period: int = 1
    second: bool = True
    prior: float = .5
    scale: float = 1.


def _validate(rule):
    if not isinstance(rule,RouteRule):
        raise ValueError("Expected RouteRule")
    if (rule.strategy not in (*STRATEGIES,"original") or type(rule.second) is not bool
            or any(isinstance(v,bool) or not isinstance(v,Real) or not np.isfinite(v)
                   for v in (rule.fraction,rule.prior,rule.scale))
            or not 0 <= rule.fraction <= 1 or not 0 < rule.prior < 1 or not 0 < rule.scale <= 2
            or isinstance(rule.period,bool) or not isinstance(rule.period,Integral) or rule.period < 1
            or rule.strategy=="gaussian" and rule.scale!=1.
            or rule.strategy=="original" and rule!=RouteRule("original",0.)):
        raise ValueError("Invalid rule")


class RouteEvidenceBoost(LadderForkBoost):
    """Fixed-capacity rule selection. The supplied tuple specifies six path recipes.

    All paths share the validation holdout, coding and grouping. Within a path
    the ranking pilot uses discovery rows only. A period of k screens every kth
    iteration, starting at iteration zero. Other iterations use random features.
    """

    def __init__(self, *, n_estimators=768, random_state=0, rules=None, allowance=1.5, threshold=.65):
        super().__init__(n_estimators=n_estimators,random_state=random_state)
        self.rules = rules
        self.allowance = allowance
        self.threshold = threshold

    def fit(self,X,y,*,validation_indices=None,groups=None):
        for name in ("n_estimators","random_state"):
            v = getattr(self,name)
            if isinstance(v,bool) or not isinstance(v,Integral) or v < int(name=="n_estimators"):
                raise ValueError("Invalid "+name)
        rules = (RouteRule(),)*6 if self.rules is None else self.rules
        if not isinstance(rules,tuple) or len(rules)!=6:
            raise ValueError("Expected six path rules")
        for rule in rules:
            _validate(rule)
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
            for i,(params,n,r) in enumerate(zip(paths,lengths,rules,strict=True)):
                args = (grid,sizes,coords,y[rows],self.random_state+i,int(n),params)
                if r.strategy=="original":
                    b,trees,curve,stats = _path(*args,SubtreeBoost(power=.5),valid)
                else:
                    opt = RatioBoost(strategy=r.strategy,prior=r.prior,scale=r.scale,second=r.second)
                    b,trees,curve,stats = trajectory(*args,opt,valid,fraction=r.fraction,period=r.period)
                result.append(curve if tune else ((b,cuts,sizes,trees),stats))
            return result

        curves = train(tr,[self.n_estimators]*6,True)
        rounds,_ = path_weights(curves,len(va))
        losses = np.array([c[n-1] for c,n in zip(curves,rounds,strict=True)])
        fits = train(slice(None),rounds,False)
        self.estimators_ = [item[0] for item in fits]
        self.pruning_stats_ = np.stack([item[1] for item in fits])
        self.rules_ = rules
        self.classes_,self.center_ = classes,x.mean(axis=0)
        self.rounds_,self.validation_loss_,self.validation_curves_ = rounds,losses,curves
        for key in ("field_retention_","field_energy_","field_scatter_","rms_shift_","mean_drift_"):
            self.__dict__.pop(key,None)
        return stabilize(self,x,len(va),g,self.allowance,self.threshold)
