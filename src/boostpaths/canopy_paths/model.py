"""An estimator using the locally best axis as the first bit of each gate."""
import math
from numbers import Real, Integral

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .kernel import advance, grow, predict


MODES = ("axis", "free", "corner", "canopy")


def _matrix(x, p=None):
    a = np.asarray(x, dtype=np.float64, order="C")
    if (a.ndim!=2 or not a.shape[0] or not a.shape[1] or
            (p is not None and a.shape[1]!=p) or not np.isfinite(a).all()):
        raise ValueError("Expected finite nonempty matrix with compatible columns")
    return a


def _labels(y, n):
    y = np.asarray(y)
    if y.shape!=(n,) or (y.dtype.kind in "fc" and not np.isfinite(y).all()):
        raise ValueError("Expected finite one-dimensional labels")
    return y


def _cuts(column, bins):
    unique, counts = np.unique(column, return_counts=True)
    if len(unique)<=bins:
        return unique[:-1].copy()
    targets = np.arange(1,bins)*len(column)/bins
    ix = np.searchsorted(counts.cumsum(),targets)
    return unique[np.unique(np.minimum(ix,len(unique)-2))]


def _encode(x, cuts):
    out = np.empty(x.shape,dtype=np.uint8)
    for j,c in enumerate(cuts):
        out[:,j] = np.searchsorted(c,x[:,j],side="left")
    return out


class CanopyBoost(ClassifierMixin, BaseEstimator):
    """Binary boosted histogram trees with one or two tests at every node.

    Each gate keeps the best single threshold or replaces it by a corner or
    XOR involving that threshold and another field. The model accepts finite
    numerical columns. Calling fit with eval_set=(Xv, yv) keeps the first
    validation minimum. Refit on all training data is an explicit new fit.
    """

    def __init__(self, n_estimators=384, max_depth=6, learning_rate=.12,
                 min_leaf=16, l2=2., max_bins=128, mode="canopy", patience=50):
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
        if self.mode=="axis":
            penalty = -1.
        elif self.mode=="free":
            penalty = 0.
        for t in range(int(self.n_estimators)):
            stats.append(grow(x,sizes,y,raw,rules[t],values[t],float(self.l2),
                              int(self.min_leaf),float(self.learning_rate),penalty,
                              stack,self.mode!="corner"))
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
        self.penalty_ = penalty
        return self

    def decision_function(self, X):
        check_is_fitted(self,"rules_")
        x = _encode(_matrix(X,self.n_features_in_),self.thresholds_)
        return predict(x,self.intercept_,self.rules_,self.values_)

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack((1.-p,p))

    def predict(self, X):
        return self.classes_[(self.decision_function(X)>0.).astype(int)]

    def explain(self, X, *, reference, groups=None):
        """Return logit of the reference and exact grouped Shapley values."""
        from .explain import explain_bins
        check_is_fitted(self,"rules_")
        p = self.n_features_in_
        x = _encode(_matrix(X,p),self.thresholds_)
        ref = np.asarray(reference,dtype=np.float64)
        if ref.shape!=(p,) or not np.isfinite(ref).all():
            raise ValueError("Expected one finite reference vector")
        r = _encode(ref[None],self.thresholds_)[0]
        if groups is None:
            groups = np.arange(p)
        groups = np.asarray(groups)
        if (groups.shape!=(p,) or groups.dtype.kind not in "iu" or
                not np.array_equal(np.unique(groups),np.arange(len(np.unique(groups))))):
            raise ValueError("Expected contiguous nonnegative integer group labels")
        base, phi = explain_bins(x,r,np.ascontiguousarray(groups,dtype=np.int64),
                                 self.rules_,self.values_)
        return float(base+self.intercept_),phi
