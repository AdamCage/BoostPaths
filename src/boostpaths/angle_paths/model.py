"""Regularized node contrasts with correlation-aware pair selection."""
import math
from numbers import Real, Integral

import numpy as np

from ..canopy_paths import CanopyBoost
from ..canopy_paths.model import _matrix, _labels, _encode, _cuts
from ..canopy_paths.kernel import advance, predict
from ..horizon_paths import AdaptiveCanopyBoost
from ..horizon_paths.model import _split
from .kernel import grow

MODES = ("jump","open","flat","angle","residual")
SETTINGS = ((6,.12,2.),(8,.09,2.),(8,.05,6.))


class AnglePath(CanopyBoost):
    """Single configuration. Leaf values sum Hessian-centered jumps.

    The stored predicates and inference interface are those of CanopyBoost.
    Evaluation on a separate validation set keeps the first loss minimum.
    """
    def __init__(self, n_estimators=1536, max_depth=6, learning_rate=.12,
                 min_leaf=16, l2=2., max_bins=128, mode="angle", patience=50):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_leaf = min_leaf
        self.l2 = l2
        self.max_bins = max_bins
        self.mode = mode
        self.patience = patience

    def _check(self):
        for v in (self.n_estimators,self.max_depth,self.min_leaf,self.max_bins,self.patience):
            if isinstance(v,bool) or not isinstance(v,Integral) or v<1:
                raise ValueError("Expected positive integer settings")
        if self.max_depth>10 or not 2<=self.max_bins<=256 or self.mode not in MODES:
            raise ValueError("Unknown mode, depth over 10 or bin count outside [2,256]")
        for v in (self.l2,self.learning_rate):
            if not isinstance(v,Real) or isinstance(v,bool) or not math.isfinite(v) or v<=0.:
                raise ValueError("Regularization and learning rate must be finite and positive")
        if self.learning_rate>1.:
            raise ValueError("Learning rate above one")

    def fit(self, X, y, *, eval_set=None):
        self._check()
        X = _matrix(X)
        n,p = X.shape
        y = _labels(y,n)
        labels = np.unique(y)
        if len(labels)!=2:
            raise ValueError("CanopyBoost requires binary targets")
        y = (y==labels[1]).astype(np.float64)
        cuts = tuple(_cuts(X[:,j],self.max_bins) for j in range(p))
        x = _encode(X,cuts)
        sizes = np.array([len(c) for c in cuts],dtype=np.int32)
        d = int(self.max_depth)
        limit = (1<<d)-1
        rules = np.full((self.n_estimators,limit,5),-1,dtype=np.int32)
        values = np.zeros((self.n_estimators,2*limit+1))
        start = math.log(y.sum()/(n-y.sum()))
        raw = np.full(n,start)
        if eval_set is not None:
            v,z = eval_set
            v = _encode(_matrix(v,p),cuts)
            z = _labels(z,len(v))
            if not np.isin(z,labels).all():
                raise ValueError("Unknown validation class")
            z = (z==labels[1]).astype(np.float64)
            check = np.full(len(v),start)
        stack = np.empty((d+1,p,int(sizes.max())+1,3))
        best,keep,curve,stats = np.inf,int(self.n_estimators),[],[]
        penalty = 2.*math.log(5*max(1,p-1))
        mode = MODES.index(self.mode)
        for t in range(int(self.n_estimators)):
            stats.append(grow(x,sizes,y,raw,rules[t],values[t],float(self.l2),
                              int(self.min_leaf),float(self.learning_rate),penalty,
                              stack,mode))
            if eval_set is not None:
                change = predict(v,0.,rules[t:t+1],values[t:t+1])
                loss = advance(check,change,z)
                curve.append(loss)
                if loss<best:
                    best,keep = loss,t+1
                if t+1-keep>=self.patience:
                    break
        self.n_features_in_,self.classes_ = p,labels
        self.intercept_,self.thresholds_ = start,cuts
        self.rules_,self.values_ = rules[:keep].copy(),values[:keep].copy()
        self.n_estimators_,self.evaluated_ = keep,len(stats)
        self.validation_curve_ = np.asarray(curve)
        self.counts_ = np.asarray(stats[:keep])
        self.penalty_ = 0. if mode<2 else penalty
        return self


class AngleBoost(AdaptiveCanopyBoost):
    """Binary classifier selecting one of three paths by validation loss.

    Validation indices refer to rows of fit(). An independent test set must
    remain outside fit(). On grouped or temporal tasks supply the split.
    As in AdaptiveCanopyBoost, audit() examines a small pool of references.
    """
    def __init__(self,n_estimators=1536,*,mode="angle",patience=50,
                 validation_fraction=.2,random_state=0):
        super().__init__(n_estimators=n_estimators,patience=patience,
                         validation_fraction=validation_fraction,random_state=random_state)
        self.mode = mode

    def _candidate(self,i,steps):
        depth,rate,reg = SETTINGS[i]
        return AnglePath(n_estimators=steps,patience=self.patience,mode=self.mode,
                         max_depth=depth,learning_rate=rate,l2=reg)

    def fit(self,X,y,*,validation_indices=None):
        X = _matrix(X)
        y = _labels(y,len(X))
        if np.unique(y).size!=2:
            raise ValueError("Expected two classes")
        tr,va = _split(y,validation_indices,self.validation_fraction,self.random_state)
        a,b,valid = X[tr],y[tr],(X[va],y[va])
        curves = []
        for i in range(len(SETTINGS)):
            path = self._candidate(i,self.n_estimators).fit(a,b,eval_set=valid)
            if not np.isfinite(path.validation_curve_).all():
                raise ArithmeticError("Nonfinite validation loss")
            curves.append(path.validation_curve_.copy())
        loss,choice,rounds = min((float(v.min()),i,int(v.argmin())+1)
                                 for i,v in enumerate(curves))
        model = self._candidate(choice,rounds).fit(X,y)
        self.n_features_in_,self.classes_ = model.n_features_in_,model.classes_
        self.validation_curves_,self.validation_loss_ = tuple(curves),loss
        self.choice_,self.n_estimators_ = choice,rounds
        self.mode_,self.max_depth_,self.learning_rate_,self.l2_ = self.mode,*SETTINGS[choice]
        self.model_ = model
        return self
