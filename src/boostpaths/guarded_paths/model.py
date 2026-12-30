"""Three charged pair-split paths with protection against validation label exchanges."""
from numbers import Integral
import numpy as np
from sklearn.utils.validation import check_is_fitted

from ..angle_paths import AnglePath
from ..canopy_paths import CanopyBoost
from ..canopy_paths.model import _matrix, _labels
from ..horizon_paths import AdaptiveCanopyBoost
from ..horizon_paths.model import _split
from ..capped_paths.model import settings
from .pool import solve,default_pairs


def compile_forest(paths,weights):
    """Fold a logit pool into a single numeric forest with the original split masks."""
    w = np.asarray(weights,dtype=float)
    if (len(paths)!=3 or w.shape!=(3,) or not np.isfinite(w).all() or
            w.min()<0. or abs(float(w.sum())-1.)>1.e-12):
        raise ValueError("Three nonnegative weights summing to one required")
    base = paths[0]
    for path in paths:
        check_is_fitted(path,"rules_")
        if (path.n_features_in_!=base.n_features_in_ or
                not np.array_equal(path.classes_,base.classes_) or
                any(not np.array_equal(a,b) for a,b in
                    zip(path.thresholds_,base.thresholds_,strict=True))):
            raise ValueError("Incompatible columns, classes or cuts")
    active = [(a,m) for a,m in zip(w,paths) if a>0.]
    depth = max(m.max_depth for a,m in active)
    n = sum(m.n_estimators_ for a,m in active)
    forest = CanopyBoost(n_estimators=n,max_depth=depth,max_bins=base.max_bins)
    forest.classes_ = base.classes_.copy()
    forest.n_features_in_ = base.n_features_in_
    forest.thresholds_ = tuple(v.copy() for v in base.thresholds_)
    forest.n_estimators_ = n
    forest.intercept_ = float(sum(a*m.intercept_ for a,m in active))
    cap = (1<<depth)-1
    forest.rules_ = np.full((n,cap,5),-1,dtype=np.int32)
    forest.values_ = np.zeros((n,2*cap+1))
    start = 0
    for a,m in active:
        stop = start+m.n_estimators_
        forest.rules_[start:stop,:m.rules_.shape[1]] = m.rules_
        forest.values_[start:stop,:m.values_.shape[1]] = a*m.values_
        start = stop
    return forest


class GuardBoost(AdaptiveCanopyBoost):
    """Binary classification with exact grouped logit Shapley values.

    Three paths use the first three Flat configurations from study 246.
    Their validation logits are pooled against the first model. A positive
    exchange budget robustifies the validation contrast. The guarantee
    conditions on fitted paths and their stopping times. Choose explicit
    validation_indices for time-ordered or grouped observations.
    """
    def __init__(self,n_estimators=1536,*,pairs=None,validation_fraction=.2,random_state=0):
        super().__init__(n_estimators=n_estimators,patience=50,
                         validation_fraction=validation_fraction,random_state=random_state)
        self.pairs = pairs

    def fit(self,X,y,*,validation_indices=None):
        x = _matrix(X)
        y = _labels(y,len(x))
        labels = np.unique(y)
        if len(labels)!=2:
            raise ValueError("Two classes required")
        tr,va = _split(y,validation_indices,self.validation_fraction,self.random_state)
        target = (y[va]==labels[1]).astype(np.int64)
        if np.unique(y[tr]).size!=2:
            raise ValueError("Both classes required in inner training")
        k = default_pairs(target) if self.pairs is None else self.pairs
        if (not isinstance(k,Integral) or isinstance(k,bool)
                or not 0<=k<=min(int(target.sum()),len(va)-int(target.sum()))):
            raise ValueError("Invalid exchange budget")
        train,valid = (x[tr],y[tr]),(x[va],y[va])
        paths = [AnglePath(**settings(i,self.n_estimators)).fit(*train,eval_set=valid)
                 for i in range(3)]
        logits = np.column_stack([p.decision_function(valid[0]) for p in paths])
        chosen = solve(logits,target,k)
        forest = compile_forest(paths,chosen.weights)
        self.classes_,self.n_features_in_ = labels,x.shape[1]
        self.solution_,self.pairs_ = chosen,int(k)
        self.weights_ = np.asarray(chosen.weights)
        self.validation_curves_ = tuple(p.validation_curve_.copy() for p in paths)
        self.rounds_ = tuple(p.n_estimators_ for p in paths)
        self.n_estimators_ = forest.n_estimators_
        self.validation_loss_ = float(paths[0].validation_curve_.min())+chosen.clean
        self.model_ = forest
        return self

    def active_paths(self):
        """Map indices of the three proposals to slices of the deployed forest."""
        check_is_fitted(self,"weights_")
        start,parts = 0,{}
        for j,(w,n) in enumerate(zip(self.weights_,self.rounds_)):
            if w>0.:
                parts[j] = slice(start,start+n)
                start += n
        return parts
